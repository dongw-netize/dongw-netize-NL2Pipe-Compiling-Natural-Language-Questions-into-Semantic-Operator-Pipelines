# lotus_hotfixes.py
"""
LOTUS framework hotfixes — monkey-patches for known issues.
"""


def apply_all():
    """Apply all LOTUS hotfixes."""
    _patch_df2text_fuzzy_match()
    _patch_lm_max_tokens_for_reasoning_models()
    print("[lotus_hotfixes] All patches applied.")


def _patch_lm_max_tokens_for_reasoning_models():
    """
    Fix: LOTUS LM defaults to max_tokens=512 (lotus/models/lm.py:65).
    For gpt-5 / o1 / o3 reasoning models the budget is shared between
    invisible reasoning tokens and visible output. 512 is consumed by
    reasoning alone, leaving an empty visible response, which OpenAI
    raises as BadRequestError("Could not finish the message because
    max_tokens or model output limit was reached").

    Patch: when the model name contains "gpt-5", "o1", or "o3" and the
    caller didn't pass max_tokens explicitly, bump default to 4096.
    """
    from lotus.models import LM

    _orig_init = LM.__init__
    _REASONING_PREFIXES = ("gpt-5", "o1", "o3")

    def _patched_init(self, *args, **kwargs):
        if "max_tokens" not in kwargs:
            model_name = kwargs.get("model") or (args[0] if args else "")
            if any(p in str(model_name).lower() for p in _REASONING_PREFIXES):
                kwargs["max_tokens"] = 4096
        return _orig_init(self, *args, **kwargs)

    LM.__init__ = _patched_init


def _patch_df2text_fuzzy_match():
    """
    Fix: df2text() returns [""] * len(df) when column names from the
    instruction don't match the DataFrame (e.g., after sem_join renames
    'role' to 'role_right').

    Patch: fuzzy-match missing columns against _right / _left suffixed names.
    """
    from lotus.templates import task_instructions

    _orig_df2text = task_instructions.df2text

    def _patched_df2text(df, cols):
        resolved = []
        for col in cols:
            if col in df.columns:
                resolved.append(col)
            else:
                # Try _right / _left suffix match
                matched = None
                for suffix in ("_right", "_left"):
                    candidate = col + suffix
                    if candidate in df.columns:
                        matched = candidate
                        break
                if matched:
                    print(f"  [lotus_hotfix] df2text: '{col}' not found, using '{matched}'")
                    resolved.append(matched)
                # else: drop it, _orig_df2text will handle

        return _orig_df2text(df, resolved if resolved else cols)

    task_instructions.df2text = _patched_df2text
