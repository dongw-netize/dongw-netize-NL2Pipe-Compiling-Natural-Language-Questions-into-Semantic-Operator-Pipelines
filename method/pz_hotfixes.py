# pz_hotfixes.py
"""
Consolidated Palimpzest hotfixes, cache disabling, litellm diagnostics,
and operator-level execution logging.

Usage:
    from method.pz_hotfixes import apply_all
    litellm_diag_count = apply_all()
"""
import json
import re
import inspect
import textwrap


# ==============================================================================
# litellm diagnostics counter (shared across modules)
# ==============================================================================
litellm_diag_count = {"ok": 0, "err": 0}


# ==============================================================================
# 1. Disable PZ internal cache
# ==============================================================================
def disable_pz_cache():
    from palimpzest.query.execution import execution_strategy

    _orig_init = execution_strategy.ExecutionStrategy.__init__

    def _nocache_init(self, *a, **kw):
        _orig_init(self, *a, **kw)
        self.cache = type(
            "NoCache",
            (),
            {
                "__contains__": lambda s, k: False,
                "__setitem__": lambda s, k, v: None,
                "__getitem__": lambda s, k: None,
            },
        )()

    execution_strategy.ExecutionStrategy.__init__ = _nocache_init


# ==============================================================================
# 2. litellm completion diagnostics
# ==============================================================================
def patch_litellm_diagnostics():
    import litellm as _litellm

    _orig_litellm_completion = _litellm.completion

    def _litellm_completion_diag(*args, **kwargs):
        try:
            result = _orig_litellm_completion(*args, **kwargs)
            litellm_diag_count["ok"] += 1
            return result
        except Exception as exc:
            litellm_diag_count["err"] += 1
            model = kwargs.get("model", args[0] if args else "?")
            print(f"    [DIAG-litellm] EXCEPTION model={model}: {type(exc).__name__}: {exc}")
            raise

    _litellm.completion = _litellm_completion_diag


# ==============================================================================
# 3. Palimpzest bug hotfixes
# ==============================================================================
def apply_hotfixes():
    # Patch -1: MockProgressManager missing incr_overall_progress_cost (PZ 1.3.4 bug)
    try:
        from palimpzest.utils.progress import MockProgressManager

        if not hasattr(MockProgressManager, "incr_overall_progress_cost"):
            MockProgressManager.incr_overall_progress_cost = lambda self, cost_delta: None
    except Exception:
        pass

    # Patch 0: Dataset._compute_dataset_id — unhashable dict fix
    try:
        for mod_path in ["palimpzest.core.data.dataset", "palimpzest.dataset"]:
            try:
                mod = __import__(mod_path, fromlist=["Dataset"])
                PZDataset = getattr(mod, "Dataset", None)
                if PZDataset:
                    break
            except ImportError:
                continue
        else:
            raise ImportError("Cannot find palimpzest Dataset class")

        from palimpzest.utils.hash_helpers import hash_for_serialized_dict

        _orig = PZDataset._compute_dataset_id

        def _safe(self):
            try:
                return _orig(self)
            except TypeError as e:
                if "unhashable type: 'dict'" not in str(e):
                    raise
                op_id = self._operator.get_logical_op_id()
                if isinstance(op_id, (dict, list)):
                    op_id = json.dumps(op_id, sort_keys=True, default=str)
                return hash_for_serialized_dict(
                    {
                        "source_ids": [s.id for s in self._sources],
                        "logical_op_id": op_id,
                    }
                )

        PZDataset._compute_dataset_id = _safe
    except Exception:
        pass

    # Patch 1: Optimizer.construct_group_tree — dict vs frozenset
    try:
        from palimpzest.query.optimizer.optimizer import Optimizer
        import palimpzest.query.optimizer.optimizer as opt_mod

        src = textwrap.dedent(inspect.getsource(Optimizer.construct_group_tree))
        pat = r'all_properties\["maps"\]\s*=\s*set\(\s*\[\s*model_fields_dict\s*\]\s*\)'
        rep = 'all_properties["maps"] = set([frozenset(model_fields_dict.keys())])'
        if re.search(pat, src):
            exec(re.sub(pat, rep, src, count=1), opt_mod.__dict__)
            Optimizer.construct_group_tree = opt_mod.__dict__["construct_group_tree"]
    except Exception:
        pass

    # Patch 2: PromptStrategy.is_audio_prompt
    try:
        from palimpzest.query.operators.aggregate import PromptStrategy

        if not hasattr(PromptStrategy, "is_audio_prompt"):
            PromptStrategy.is_audio_prompt = lambda self: False
    except Exception:
        pass

    # Patch 3: SemanticAggregate NoneType fix
    try:
        import palimpzest.query.operators.aggregate as agg_mod

        SemAgg = getattr(agg_mod, "SemanticAggregate", None)
        if SemAgg:
            _orig_call = SemAgg.__call__

            def _patched(self, candidates, *a, **kw):
                real = self.output_schema

                class Wrapper:
                    model_fields = real.model_fields
                    __name__ = real.__name__
                    __qualname__ = real.__qualname__

                    def __call__(_, **d):
                        for f in real.model_fields:
                            d.setdefault(f, "")
                        return real.model_construct(**d)

                    def __getattr__(_, name):
                        return getattr(real, name)

                self.output_schema = Wrapper()
                try:
                    return _orig_call(self, candidates, *a, **kw)
                except TypeError as e:
                    if "'NoneType' object is not subscriptable" in str(e):
                        print(
                            f"  SemanticAggregate: LLM returned None, returning empty answer"
                        )
                        from palimpzest.core.elements.records import (
                            DataRecord,
                            DataRecordSet,
                            RecordOpStats,
                        )

                        data_item = real.model_construct(answer="Error")
                        dr = DataRecord.from_agg_parents(
                            data_item, parent_records=candidates
                        )
                        op_stats = RecordOpStats(
                            record_id=dr._id,
                            record_parent_ids=dr._parent_ids,
                            record_source_indices=dr._source_indices,
                            record_state=dr.to_dict(include_bytes=False),
                            full_op_id=self.get_full_op_id(),
                            logical_op_id=self.logical_op_id,
                            op_name=self.op_name(),
                            time_per_record=0.0,
                            cost_per_record=0.0,
                            model_name=self.get_model_name(),
                        )
                        return DataRecordSet([dr], [op_stats])
                    raise
                finally:
                    self.output_schema = real

            SemAgg.__call__ = _patched
    except Exception:
        pass


# ==============================================================================
# 4. Operator-level execution logging
# ==============================================================================
_TRUNC = 80
_SKIP_FIELDS = {"image_content_b64"}


def _fmt_record(rec, fields=None):
    try:
        names = fields or rec.get_field_names()
        parts = []
        for f in names:
            if f in _SKIP_FIELDS:
                continue
            v = str(rec[f])
            if len(v) > _TRUNC:
                v = v[:_TRUNC] + "..."
            parts.append(f"{f}={v!r}")
        return "{" + ", ".join(parts) + "}"
    except Exception:
        return "<record>"


def apply_operator_logging():
    # --- sem_filter (FilterOp) ---
    try:
        from palimpzest.query.operators.filter import FilterOp, LLMFilter
        import time as _time

        _orig_filter_call = FilterOp.__call__

        def _filter_logged(self, candidate, *a, **kw):
            result = _orig_filter_call(self, candidate, *a, **kw)
            passed = (
                getattr(result.data_records[0], "_passed_operator", None)
                if result.data_records
                else None
            )
            print(f"    [sem_filter] passed={passed} | {_fmt_record(candidate)}")
            return result

        FilterOp.__call__ = _filter_logged

        # --- Diagnostic: patch LLMFilter.filter to detect $0 cost root cause ---
        _orig_llm_filter = LLMFilter.filter

        def _llm_filter_diag(self, candidate, *a, **kw):
            t0 = _time.time()
            try:
                result = _orig_llm_filter(self, candidate, *a, **kw)
            except Exception as exc:
                print(f"    [DIAG] LLMFilter.filter EXCEPTION: {type(exc).__name__}: {exc}")
                raise
            dt = _time.time() - t0
            field_answers, gen_stats = result
            cost = getattr(gen_stats, 'cost_per_record', 0) or 0
            model = getattr(self, 'model', '?')
            if dt < 0.05 and cost == 0:
                print(
                    f"    [DIAG] $0/fast filter: model={model}, dt={dt:.3f}s, "
                    f"passed={field_answers.get('passed_operator')}, "
                    f"filter={getattr(self, 'filter_obj', '?')}"
                )
            return result

        LLMFilter.filter = _llm_filter_diag
    except Exception as e:
        print(f"  [DIAG] Failed to patch LLMFilter: {e}")

    # --- sem_map (ConvertOp / LLMConvert) ---
    try:
        from palimpzest.query.operators.convert import ConvertOp

        _orig_convert_call = ConvertOp.__call__

        def _convert_logged(self, candidate, *a, **kw):
            result = _orig_convert_call(self, candidate, *a, **kw)
            for dr in result.data_records:
                new_fields = self.generated_fields
                print(
                    f"    [sem_map] new_fields={new_fields} | {_fmt_record(dr, new_fields)}"
                )
            return result

        ConvertOp.__call__ = _convert_logged
    except Exception:
        pass

    # --- sem_join (JoinOp) ---
    try:
        from palimpzest.query.operators.join import JoinOp

        _orig_join_call = JoinOp.__call__

        def _join_logged(self, left_candidates, right_candidates, *a, **kw):
            result = _orig_join_call(self, left_candidates, right_candidates, *a, **kw)
            record_set = result[0] if isinstance(result, tuple) else result
            matched = sum(
                1
                for r in record_set.data_records
                if getattr(r, "_passed_operator", False)
            )
            total = len(record_set.data_records)
            print(
                f"    [sem_join] {matched}/{total} pairs matched | left={len(left_candidates)}, right={len(right_candidates)}"
            )
            for dr in record_set.data_records:
                if getattr(dr, "_passed_operator", False):
                    print(f"      matched: {_fmt_record(dr)}")
            return result

        JoinOp.__call__ = _join_logged
    except Exception:
        pass

    # --- sem_agg (SemanticAggregate) ---
    # Already patched in apply_hotfixes; add logging to the existing patch
    try:
        import palimpzest.query.operators.aggregate as agg_mod

        SemAgg = getattr(agg_mod, "SemanticAggregate", None)
        if SemAgg:
            _prev_call = SemAgg.__call__

            def _agg_logged(self, candidates, *a, **kw):
                result = _prev_call(self, candidates, *a, **kw)
                n_in = len(candidates)
                for dr in result.data_records:
                    new_fields = self.generated_fields
                    print(
                        f"    [sem_agg] {n_in} records -> {_fmt_record(dr, new_fields)}"
                    )
                return result

            SemAgg.__call__ = _agg_logged
    except Exception:
        pass


# ==============================================================================
# 5. Redirect pz.Model.GPT_5_MINI -> openai/gpt-5.4-mini
# ==============================================================================
def patch_pz_model_to_5_4_mini():
    """Redirect pz.Model.GPT_5_MINI from gpt-5-mini-2025-08-07 to gpt-5.4-mini.

    Palimpzest's Model enum doesn't yet include a GPT_5_4_MINI entry, but the
    rest of the project (LOTUS/Nirvana adapters, judge, codegen) is on
    gpt-5.4-mini. To keep cross-backend execution-side model parity, we
    monkey-patch:
      1. The enum's underlying _value_ string (so litellm is called with the
         new model id).
      2. The reverse lookup map _value2member_map_.
      3. The MODEL_CARDS dict (so PZ's cost tracking uses the right pricing).

    Pricing source: platform.openai.com/docs/models/gpt-5.4-mini (verified 2026-04).
    Input $0.75/1M, output $4.50/1M, cached input $0.075/1M (PZ doesn't
    distinguish cached, so we use the upper bound — same convention as
    mapper_cost_tracker._PRICES).
    """
    try:
        from palimpzest.constants import Model, MODEL_CARDS
    except ImportError:
        return

    OLD_VALUE = "openai/gpt-5-mini-2025-08-07"
    NEW_VALUE = "openai/gpt-5.4-mini"

    # Idempotency: if already patched, skip
    if Model.GPT_5_MINI._value_ == NEW_VALUE:
        return

    # 1. Swap the enum's underlying value
    Model.GPT_5_MINI._value_ = NEW_VALUE

    # 2. Update the reverse-lookup map so Model("openai/gpt-5.4-mini") works
    if OLD_VALUE in Model._value2member_map_:
        del Model._value2member_map_[OLD_VALUE]
    Model._value2member_map_[NEW_VALUE] = Model.GPT_5_MINI

    # 3. Re-key MODEL_CARDS with corrected pricing
    if OLD_VALUE in MODEL_CARDS:
        card = dict(MODEL_CARDS.pop(OLD_VALUE))  # copy to avoid mutating shared
        card["usd_per_input_token"] = 0.75 / 1e6
        card["usd_per_output_token"] = 4.50 / 1e6
        # seconds_per_output_token: keep PZ's estimate (0.0135) as a stand-in
        MODEL_CARDS[NEW_VALUE] = card


# ==============================================================================
# 6. Convenience: apply everything at once
# ==============================================================================
def apply_all():
    """Apply all hotfixes, cache disabling, litellm diagnostics, and operator logging.

    Returns the litellm_diag_count dict so callers can inspect it later.
    """
    # NOTE: patch_pz_model_to_5_4_mini() is intentionally NOT called here.
    # The 5.4-mini migration was reverted (rate-limit issues on new model tier).
    # Function is kept defined below for future re-enable.
    patch_litellm_diagnostics()
    apply_hotfixes()
    apply_operator_logging()
    return litellm_diag_count
