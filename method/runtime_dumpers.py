"""
Per-dataset runtime-context dumpers.

Each dumper:
  - Loads raw dataset + aux files using the conventional project paths
  - Calls the dataset's resolver function
  - Returns a list of resolved runtime contexts
    (each is a dict with keys like `table_rows`, `text_docs`, `image_docs`, `question`)

These runtime contexts are the ACTUAL VIEW Phase B sees at runtime — much more
useful as input to gen_dataset_config than raw file schema.

Usage:
    from method.runtime_dumpers import DUMPERS
    runtime_samples = DUMPERS["hotpotqa"](n=10)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def dump_hotpotqa(n: int = 10) -> list[dict]:
    """HotpotQA: text-only, self-contained in each sample."""
    from evaluation.benchmarks.hotpotqa import load_hotpotqa_data, resolve_hotpotqa_context

    data_file = _PROJECT_ROOT / "data/HotPotQA/hotpot_dev_distractor_v1.json"
    samples = load_hotpotqa_data(data_file)[:n]
    return [resolve_hotpotqa_context(s) for s in samples]


def dump_hybridqa(n: int = 10) -> list[dict]:
    """HybridQA: dev.json + WikiTables-WithLinks aux dirs (tables + passages)."""
    import json
    from evaluation.benchmarks.hybridqa import resolve_hybridqa_context

    data_file = _PROJECT_ROOT / "data/HybridQA/dev.json"
    with open(data_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    out: list[dict] = []
    for s in samples:
        try:
            out.append(resolve_hybridqa_context(s))
        except Exception as e:
            print(f"  [dump_hybridqa] skip {s.get('question_id','?')[:10]}: {e}")
        if len(out) >= n:
            break
    return out


def dump_hotpotqa_alias(n: int = 10) -> list[dict]:
    return dump_hotpotqa(n)


def dump_tatqa(n: int = 10) -> list[dict]:
    """TAT-QA: each 'context' holds a table + paragraphs + multiple questions."""
    from evaluation.benchmarks.tatqa import load_tatqa_data, resolve_tatqa_context

    data_file = _PROJECT_ROOT / "data/TAT-QA/tatqa_dataset_dev.json"
    contexts = load_tatqa_data(data_file)

    # TAT-QA's resolver takes (context, question_obj) — flatten to per-question
    out: list[dict] = []
    for ctx in contexts:
        for q in ctx.get("questions", []):
            out.append(resolve_tatqa_context(ctx, q))
            if len(out) >= n:
                return out
    return out


def dump_manymodalqa(n: int = 10) -> list[dict]:
    """ManyModalQA: self-contained per sample (text/image/table embedded)."""
    import json

    from method.pz_compiler import resolve_manymodal_context

    data_file = _PROJECT_ROOT / "data/ManyModalQAData/official_aaai_split_dev_data.json"
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    images_cache = _PROJECT_ROOT / "data/ManyModalQAData/images_cache"
    images_cache_str = str(images_cache) if images_cache.exists() else None

    out: list[dict] = []
    for s in data[:n]:
        try:
            out.append(resolve_manymodal_context(s, images_cache_dir=images_cache_str))
        except Exception as e:
            print(f"  [dump_manymodalqa] skip sample: {e}")
    return out


def dump_mmqa(n: int = 10) -> list[dict]:
    """MMQA: dev.jsonl + tables/texts/images aux jsonl files."""
    import json

    from method.pz_compiler import resolve_mmqa_context

    base = _PROJECT_ROOT / "data/MMQA"
    main_file = base / "MMQA_dev.jsonl/multimodalqa_final_dataset_pipeline_camera_ready_MMQA_dev.jsonl"
    tables_file = base / "MMQA_tables.jsonl/multimodalqa_final_dataset_pipeline_camera_ready_MMQA_tables.jsonl"
    texts_file = base / "MMQA_texts.jsonl/multimodalqa_final_dataset_pipeline_camera_ready_MMQA_texts.jsonl"
    images_file = base / "MMQA_images.jsonl/multimodalqa_final_dataset_pipeline_camera_ready_MMQA_images.jsonl"
    images_dir = base / "final_dataset_images"

    def _load_jsonl(p: Path) -> dict:
        """Load a jsonl file into {id: record} lookup (following benchmark helpers)."""
        out: dict = {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rid = r.get("id") or r.get("uid") or ""
                if not rid:
                    continue
                # normalize table: flatten to header + table_rows matching benchmark pattern
                if "table" in r and isinstance(r["table"], dict):
                    tbl = r["table"]
                    header = tbl.get("header", [])
                    rows = tbl.get("table_rows", [])
                    normalized: list[list[str]] = []
                    for row in rows:
                        nrow = []
                        for cell in row:
                            if isinstance(cell, dict):
                                nrow.append(cell.get("text", ""))
                            else:
                                nrow.append(str(cell))
                        normalized.append(nrow)
                    out[rid] = {
                        "header": header,
                        "rows": normalized,
                        "title": r.get("title", ""),
                    }
                elif "text" in r or "content" in r:
                    text = r.get("text", r.get("content", ""))
                    if isinstance(text, list):
                        text = "\n".join(text)
                    out[rid] = text
                else:
                    # image record: keep as-is
                    out[rid] = {
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "path": r.get("path", f"{rid}.jpg"),
                    }
        return out

    tables_lookup = _load_jsonl(tables_file) if tables_file.exists() else {}
    texts_lookup = _load_jsonl(texts_file) if texts_file.exists() else {}
    images_lookup = _load_jsonl(images_file) if images_file.exists() else {}

    # Load main samples
    samples: list = []
    with open(main_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
            if len(samples) >= n:
                break

    out: list[dict] = []
    for s in samples:
        try:
            out.append(resolve_mmqa_context(
                s,
                tables_lookup=tables_lookup,
                texts_lookup=texts_lookup,
                images_lookup=images_lookup,
                images_files_dir=str(images_dir) if images_dir.exists() else None,
            ))
        except Exception as e:
            print(f"  [dump_mmqa] skip {s.get('qid','?')[:10]}: {e}")
    return out


DUMPERS: dict[str, Callable[[int], list[dict]]] = {
    "hotpotqa": dump_hotpotqa,
    "hybridqa": dump_hybridqa,
    "tatqa": dump_tatqa,
    "manymodalqa": dump_manymodalqa,
    "mmqa": dump_mmqa,
}


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python runtime_dumpers.py <dataset> [n]")
        print(f"Available: {', '.join(DUMPERS.keys())}")
        sys.exit(1)
    name = sys.argv[1].lower()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if name not in DUMPERS:
        print(f"Unknown dataset '{name}'. Available: {', '.join(DUMPERS.keys())}")
        sys.exit(1)
    samples = DUMPERS[name](n)
    print(f"Got {len(samples)} runtime samples")
    if samples:
        print("\nFirst sample keys:", list(samples[0].keys()))
        for key in ("table_rows", "text_docs", "image_docs"):
            v = samples[0].get(key)
            if isinstance(v, list):
                print(f"  {key}: {len(v)} items")
                if v and isinstance(v[0], dict):
                    print(f"    first row keys: {list(v[0].keys())}")
