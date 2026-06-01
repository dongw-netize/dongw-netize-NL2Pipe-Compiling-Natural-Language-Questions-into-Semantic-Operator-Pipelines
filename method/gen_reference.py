# gen_reference.py
"""
Agent that auto-generates LLM-friendly API reference documents from:
  1. Framework docs URL (auto-fetched and crawled)
  2. Dataset config JSON (user provides data sources; question types auto-derived)
  3. Built-in constraints + helper functions (PZ workarounds, always included)

Usage:
    python gen_reference.py --doc-url https://palimpzest.org/docs/intro --dataset-config backends/mmqa.json
    python gen_reference.py --doc-url https://palimpzest.org/docs/intro --dataset-config backends/mmqa.json -o pz_reference_for_llm.md
    python gen_reference.py --doc-url https://palimpzest.org/docs/intro --dataset-config backends/mmqa.json --skip-crawl
"""
import os, json, argparse, re, time, urllib.request
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# 1. Documentation Crawler
# ==============================================================================

_KNOWN_DOC_SITES = {
    "palimpzest.org": [
        "/docs/user-guide/dataset",
        "/docs/user-guide/operators/sem_map",
        "/docs/user-guide/operators/sem_filter",
        "/docs/user-guide/operators/sem_join",
        "/docs/user-guide/operators/sem_agg",
    ],
    "lotus-ai.readthedocs.io": [
        "/en/latest/examples.html",
        "/en/latest/sem_filter.html",
        "/en/latest/sem_join.html",
        "/en/latest/sem_agg.html",
    ],
    "raw.githubusercontent.com": [
        "/JunHao-Zhu/nirvana/main/docs/docs/index.md",
        "/JunHao-Zhu/nirvana/main/docs/docs/concepts/operators.md",
        "/JunHao-Zhu/nirvana/main/README.md",
    ],
}

# Per-backend defaults: doc URL, examples URL, signatures filename.
# These are used when the user doesn't override via CLI args.
_BACKEND_DEFAULTS = {
    "pz": {
        "doc_url": "https://palimpzest.org/docs/intro",
        "examples_url": "https://github.com/mitdbg/palimpzest/tree/main/tests/pytest",
        "signatures": "palimpzest_signatures.md",
    },
    "lutos": {
        "doc_url": "https://lotus-ai.readthedocs.io/en/latest/examples.html",
        "examples_url": "https://github.com/lotus-data/lotus/tree/main/examples/op_examples",
        "signatures": "lotus_signatures.md",
    },
    "nirvana": {
        "doc_url": "https://raw.githubusercontent.com/JunHao-Zhu/nirvana/main/README.md",
        "examples_url": None,
        "signatures": "nirvana_signatures.md",
    },
}


def _fetch_url(url: str) -> str:
    """Fetch a URL and return text content."""
    import urllib.request
    import ssl

    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  Warning: failed to fetch {url}: {e}")
        return ""

    text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&quot;", '"', text)
    text = re.sub(r"&#39;", "'", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_base_domain(url: str) -> str:
    from urllib.parse import urlparse

    return urlparse(url).netloc


def crawl_docs(doc_url: str) -> str:
    """Crawl documentation from a URL. Known sites get all subpages crawled."""
    domain = _extract_base_domain(doc_url)
    from urllib.parse import urlparse

    parsed = urlparse(doc_url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    subpages = None
    for known_domain, pages in _KNOWN_DOC_SITES.items():
        if known_domain in domain:
            subpages = pages
            break

    if subpages:
        print(f"  Known doc site: {domain}, crawling {len(subpages)} pages...")
        all_docs = []
        for page in subpages:
            url = base + page
            print(f"    Fetching {url}...")
            content = _fetch_url(url)
            if content:
                all_docs.append(f"\n--- PAGE: {page} ---\n{content}")
            time.sleep(0.5)
        return "\n".join(all_docs)
    else:
        print(f"  Unknown doc site, fetching single URL: {doc_url}")
        return _fetch_url(doc_url)


def summarize_docs(raw_docs: str, model: str = "gpt-5-mini") -> str:
    """Use LLM to extract structured API information from raw crawled docs."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    max_chars = 100000
    if len(raw_docs) > max_chars:
        raw_docs = raw_docs[:max_chars] + "\n... (truncated)"

    print(f"  Summarizing {len(raw_docs)} chars of raw docs...")

    kwargs = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a technical documentation extractor. From the raw documentation "
                    "text provided, extract a structured summary containing:\n"
                    "1. All API function signatures with their parameters and types\n"
                    "2. All code examples\n"
                    "3. Dataset/data source types and how to create them\n"
                    "4. Execution methods (how to run pipelines)\n"
                    "5. Any constraints, limitations, or gotchas mentioned\n\n"
                    "Output in clean markdown. Preserve all code examples exactly. "
                    "Be thorough but concise -- this will be used for code generation."
                ),
            },
            {"role": "user", "content": raw_docs},
        ],
    }
    if not model.startswith("o3") and "gpt-5" not in model:
        kwargs["temperature"] = 0
    resp = client.chat.completions.create(**kwargs)

    summary = resp.choices[0].message.content.strip()
    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        print(f"  Summary: {len(summary)} chars, {tokens} tokens")

    return summary


# ==============================================================================
# 1b. User-provided API Signatures (read from file)
# ==============================================================================


def load_signatures(path: str) -> str:
    """Load user-written API signatures from a text/markdown file."""
    if not path or not os.path.exists(path):
        print(f"  Warning: signatures file not found: {path}")
        return ""
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    print(f"  Loaded API signatures from {path} ({len(content)} chars)")
    return content


# ==============================================================================
# 1c. Real-world examples (from framework's own test/example dirs)
#     Takes either a local path or a GitHub tree URL. Cached in .examples_cache/
# ==============================================================================

_EXAMPLES_CACHE = _PROJECT_ROOT / ".examples_cache"


def _parse_github_tree_url(url: str) -> tuple[str, str, str, str]:
    """Parse https://github.com/<owner>/<repo>/tree/<ref>/<path> ."""
    u = url.strip().rstrip("/")
    prefix = "https://github.com/"
    if not u.startswith(prefix):
        raise ValueError(f"Not a GitHub URL: {url}")
    parts = u[len(prefix) :].split("/")
    if len(parts) < 4 or parts[2] not in ("tree", "blob"):
        raise ValueError(f"Expected .../tree/<ref>/<path>, got: {url}")
    owner, repo, _kind, ref, *path_parts = parts
    return owner, repo, ref, "/".join(path_parts)


def _fetch_examples_from_github(url: str, max_files: int = 60) -> dict:
    """Recursively fetch *.py files under a GitHub tree URL."""
    owner, repo, ref, path = _parse_github_tree_url(url)
    print(f"  [examples] {owner}/{repo}@{ref}/{path}")
    api_base = f"https://api.github.com/repos/{owner}/{repo}/contents"
    out: dict[str, str] = {}

    def _api(u):
        req = urllib.request.Request(
            u,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "gen-reference",
            },
        )
        token = os.getenv("GITHUB_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def walk(rel):
        try:
            listing = _api(f"{api_base}/{rel}?ref={ref}")
        except Exception as e:
            print(f"  [examples] skip {rel}: {e}")
            return
        if not isinstance(listing, list) or len(listing) > max_files:
            return
        for item in listing:
            if item["type"] == "dir":
                walk(item["path"])
            elif item["type"] == "file" and item["name"].endswith(".py"):
                try:
                    with urllib.request.urlopen(item["download_url"], timeout=30) as r:
                        content = r.read().decode("utf-8", errors="replace")
                except Exception as e:
                    print(f"  [examples] skip {item['path']}: {e}")
                    continue
                key = item["path"]
                if key.startswith(path + "/"):
                    key = key[len(path) + 1 :]
                out[key] = content

    walk(path)
    print(
        f"  [examples] fetched {len(out)} files, "
        f"{sum(len(v) for v in out.values())} chars"
    )
    return out


def _load_examples_from_dir(dir_path: str) -> dict:
    """Recursively load all *.py files from a local directory."""
    root = Path(dir_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Examples path not found or not a dir: {dir_path}")
    out: dict[str, str] = {}
    for f in sorted(root.rglob("*.py")):
        rel = str(f.relative_to(root)).replace("\\", "/")
        try:
            out[rel] = f.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  [examples] skip {rel}: {e}")
    print(
        f"  [examples] loaded {len(out)} files from {root} "
        f"({sum(len(v) for v in out.values())} chars)"
    )
    return out


def _format_examples(examples: dict) -> str:
    """Concatenate example files into a single markdown string."""
    if not examples:
        return ""
    parts = []
    for rel in sorted(examples.keys()):
        parts.append(f"\n### `{rel}`\n```python\n{examples[rel].rstrip()}\n```\n")
    return "".join(parts)


def load_examples(
    url: str | None,
    path: str | None,
    cache_key: str | None = None,
    refresh: bool = False,
) -> str:
    """Resolve examples input to a formatted markdown string.

    Priority: if both url and path given, path wins.
    URL results are cached under .examples_cache/<cache_key>.md .
    """
    if path:
        examples = _load_examples_from_dir(path)
        return _format_examples(examples)

    if not url:
        return ""

    _EXAMPLES_CACHE.mkdir(exist_ok=True)
    if cache_key is None:
        # Derive a filesystem-safe key from the URL
        try:
            owner, repo, ref, p = _parse_github_tree_url(url)
            cache_key = f"{owner}_{repo}_{ref}_{p.replace('/', '_')}"
        except Exception:
            cache_key = re.sub(r"[^A-Za-z0-9_-]+", "_", url)
    cache_file = _EXAMPLES_CACHE / f"{cache_key}.md"

    if cache_file.exists() and not refresh:
        print(f"  [examples] using cached {cache_file}")
        return cache_file.read_text(encoding="utf-8")

    examples = _fetch_examples_from_github(url)
    formatted = _format_examples(examples)
    if formatted:
        cache_file.write_text(formatted, encoding="utf-8")
        print(f"  [examples] cached to {cache_file}")
    return formatted


# ==============================================================================
# 2. Built-in PZ Workarounds (always included, not user-configurable)
# ==============================================================================

_BACKENDS_DIR = Path(__file__).parent.parent / "backends"


def _load_backend_file(backend: str) -> str:
    """Load backend runtime rules (appended verbatim to the output reference doc as Layer 3)."""
    path = _BACKENDS_DIR / backend / "backend.md"
    if not path.exists():
        raise FileNotFoundError(f"Backend file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


# ==============================================================================
# 3. Dataset Config Loading + Validation
# ==============================================================================

_REQUIRED_FIELDS = {"name", "description", "data_sources"}


def _derive_question_types(data_sources: dict) -> list:
    """Auto-derive question types from data_sources keys."""
    sources = sorted(data_sources.keys())
    types = []

    # Single-source types
    for s in sources:
        types.append(f"{s.capitalize()}Q: answer from {s} only")

    # Two-source compose types (if >1 source)
    if len(sources) >= 2:
        for i, s1 in enumerate(sources):
            for s2 in sources[i + 1 :]:
                types.append(
                    f"Compose({s1.capitalize()}Q,{s2.capitalize()}Q): "
                    f"find entity in {s2}, then look up details in {s1}"
                )
                types.append(
                    f"Compose({s2.capitalize()}Q,{s1.capitalize()}Q): "
                    f"find entity in {s1}, then look up details in {s2}"
                )

    # Compare type (if >1 source)
    if len(sources) >= 2:
        types.append("Compare(...): compare entities across multiple sources")

    return types


def load_dataset_config(path: str) -> dict:
    """Load and validate a dataset config JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    missing = _REQUIRED_FIELDS - set(config.keys())
    if missing:
        raise ValueError(f"Dataset config missing required fields: {missing}")

    if not isinstance(config["data_sources"], dict) or not config["data_sources"]:
        raise ValueError("data_sources must be a non-empty dict")

    for source_name, source_info in config["data_sources"].items():
        if "fields" not in source_info:
            raise ValueError(f"data_source '{source_name}' missing 'fields'")

    # Auto-derive question_types if not provided
    if "question_types" not in config or not config["question_types"]:
        config["question_types"] = _derive_question_types(config["data_sources"])
        print(
            f"  Auto-derived {len(config['question_types'])} question types from data_sources"
        )

    return config


def format_dataset_config(config: dict) -> str:
    """Convert a dataset config dict into readable text for the LLM."""
    parts = [
        f"# Dataset: {config['name']}",
        f"\n{config['description']}",
        "\n## Data Sources",
    ]

    for source, info in config["data_sources"].items():
        parts.append(f"\n### {source}")
        parts.append(f"- fields: {info['fields']}")
        if "description" in info:
            parts.append(f"- description: {info['description']}")
        # Concrete runtime samples (from gen_dataset_config --use-resolver) —
        # these are MUCH more informative than abstract field lists. Show the
        # LLM exactly what Phase B will see at runtime.
        example_rows = info.get("example_rows")
        if isinstance(example_rows, list) and example_rows:
            parts.append("- example_rows (real runtime samples — Phase B will see data shaped exactly like this):")
            for i, row in enumerate(example_rows[:3], 1):
                # Truncate large values in-place for readability in the prompt
                trimmed = {}
                for k, v in row.items():
                    if isinstance(v, str) and len(v) > 300:
                        trimmed[k] = v[:300] + "..."
                    else:
                        trimmed[k] = v
                parts.append(f"  Example {i}: {json.dumps(trimmed, ensure_ascii=False)}")

    parts.append("\n## Question Types")
    qt_data = config["question_types"]
    if isinstance(qt_data, dict):
        for qt_name, qt_info in qt_data.items():
            desc = (
                qt_info.get("description", "")
                if isinstance(qt_info, dict)
                else str(qt_info)
            )
            parts.append(f"- {qt_name}: {desc}" if desc else f"- {qt_name}")
    else:
        for qt in qt_data:
            parts.append(f"- {qt}")

    return "\n".join(parts)


# ==============================================================================
# 4. Reference Generation
# ==============================================================================

_GENERATION_SYSTEM = """\
You are a technical documentation generator. Your task is to produce a concise,
LLM-friendly API reference document for a data processing framework, tailored
to a specific dataset.

You generate 2 layers:
1. **Layer 1: API Signatures** -- Function signatures with parameter descriptions.
2. **Layer 2: Golden Pipeline Examples** -- Complete, runnable code examples for each question type. Use the actual field names from the dataset config.

(Layer 3: Critical Constraints will be appended separately — do NOT generate it.)

Rules:
- Be concise. This document will be injected into an LLM system prompt for code generation.
- Use ```python code blocks for all examples.
- Every example must be self-contained and runnable (given the namespace variables).
- Show the exact parameter names as they appear in the API docs.
- Use the actual column/field names from the dataset config, not generic placeholders.
- When the dataset config includes `example_rows` for a data source, those are
  REAL runtime samples from the dataset's resolver. Use them as follows:
  * If the source's `fields` is a LIST of field names (fixed schema), you may
    reference those exact field names in golden examples.
  * If the source's `fields` starts with "DYNAMIC" (dynamic schema), the
    example_rows' specific column names are NOT stable — each question's rows
    may have COMPLETELY DIFFERENT columns. In this case you MUST NOT hardcode
    any column name from the examples. Instead, reference only guaranteed
    placeholders (the DYNAMIC warning text will tell you which ones, typically
    `{question}`). The example_rows for DYNAMIC sources are shown to you so
    you SEE the column variation — they are a warning, not a template.
- Include one golden example per question type. You MUST cover ALL question types listed in the dataset config — do not skip any.
- Layer 1 API Signatures: ONLY include dataset types that are explicitly documented in the provided API docs. Do NOT invent or guess additional dataset types.
- Compare examples MUST use ALL created datasets — do not create a dataset and then leave it unused.
- Backend-specific rules for golden examples are provided in the backend rules section below — follow them exactly.

Output ONLY the markdown for Layer 1 and Layer 2. No meta-commentary.
"""


def generate_reference(
    doc_summary: str,
    dataset_desc: str,
    source_signatures: str = "",
    examples_text: str = "",
    model: str = "gpt-5-mini",
    backend: str = "pz",
) -> str:
    """Generate an LLM-friendly reference doc."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Load backend-specific rules (appended verbatim to output as Layer 3,
    # and also given as context so LLM follows them when generating examples)
    backend_rules = _load_backend_file(backend)

    user_parts = []

    # Source signatures take priority over crawled docs
    if source_signatures:
        user_parts.append(
            "# GROUND TRUTH API Signatures (from source code — ALWAYS use these exact parameter names)\n"
        )
        user_parts.append(source_signatures)
        user_parts.append(
            "\n\n# Supplementary Documentation (for usage context only — "
            "if parameter names conflict with the source signatures above, "
            "the source signatures are CORRECT)\n"
        )

    user_parts.append(doc_summary)

    # Real-world examples from the framework's own test/example dir.
    # Authoritative for SYNTAX (signatures, placeholder conventions, output
    # access) but NOT for pipeline composition (they are single-operator demos).
    if examples_text:
        user_parts.append(
            "\n\n# SYNTAX Reference — Real-World Examples (from the framework's "
            "own test/example directory, written by the framework authors)\n\n"
            "USE THESE FOR (authoritative):\n"
            "- Exact operator signatures and parameter names\n"
            "- Placeholder / column-reference syntax as shown in these examples\n"
            "- How to access operator outputs as shown in these examples\n"
            "- Framework-level idioms and conventions\n\n"
            "DO NOT USE THESE FOR (misleading if copied):\n"
            "- Pipeline composition patterns. These examples are single-"
            "operator demos showing ONE operator in isolation.\n"
            "- Your generated golden examples MUST compose multiple operators "
            "when the question type requires it (Compose/Compare types, and "
            "any type that needs a final answer rather than a filtered result).\n"
            "- Single-source question types should still end with an "
            "aggregation/extraction step to produce a final answer, even "
            "though the demo files may show just a filter in isolation.\n"
        )
        user_parts.append(examples_text)

    user_parts.append(f"\n\n{dataset_desc}")
    # Constraints are given as context so LLM knows the rules when generating examples,
    # but they will be appended verbatim — LLM should NOT regenerate them.
    user_parts.append(
        f"\n\n(For reference when writing examples — these constraints apply:)\n{backend_rules}"
    )
    user_parts.append(
        "\n\nGenerate Layer 1 (API Signatures) and Layer 2 (Golden Pipeline Examples) ONLY. "
        "Do NOT generate Layer 3 — it will be appended automatically. "
        "Include one golden example per question type. "
        "The LLM reading this document will generate executable Python code, "
        "so accuracy of parameter names and field names is critical.",
    )

    user_msg = "\n".join(user_parts)

    print(f"Generating reference using {model} (backend: {backend})...")
    print(f"  Prompt: {len(user_msg)} chars")

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": _GENERATION_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    if not model.startswith("o3") and "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.3
    resp = client.chat.completions.create(**gen_kwargs)

    output = resp.choices[0].message.content.strip()

    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        print(f"  Output: {len(output)} chars, {tokens} tokens")

    # Append backend constraints verbatim (not LLM-generated)
    final = output + "\n\n" + backend_rules
    return final


# ==============================================================================
# 4b. Critic — select best candidate from N generated references
# ==============================================================================

_CRITIC_SYSTEM = """\
You are a code-quality reviewer comparing N candidate API-reference documents
for a semantic data processing framework. You will be given:

1. The framework's own real-world test/example code (AUTHORITATIVE syntax ground truth).
2. The dataset configuration (data sources, field info, question types).
3. N candidate reference documents (each contains API signatures + golden pipeline examples).

For EACH candidate, evaluate (score 0-10 per criterion):

A. **Syntax correctness**: Do the golden examples use the exact same operator
   signatures, parameter names, and placeholder conventions as the real examples?
   (e.g., correct placeholder syntax, correct parameter names like `user_instruction`
   not `instruction`).

B. **Dynamic-column safety**: For data sources marked as DYNAMIC, do the examples
   avoid hardcoding specific column names? Do they use only guaranteed columns?

C. **Pipeline completeness**: Does every question type have a full pipeline ending
   in an aggregation/extraction step that produces a final answer (not just a
   filtered DataFrame)?

D. **Join conventions**: Do multi-source examples properly filter BOTH inputs
   before joining? Are left/right column references correct?

E. **Coverage**: Are ALL question types from the dataset config covered?

F. **String safety**: Are operator instruction strings free of brace-escaping
   errors? If the framework uses {placeholder} syntax in instructions, those
   placeholders must appear as literal single braces in the final string —
   not double-escaped (e.g., `{{col}}` when `{col}` is needed).

G. **Context completeness**: In many frameworks, the columns/fields referenced
   in an operator instruction determine what data the LLM actually sees.
   For aggregation/extraction steps, the referenced columns MUST include the
   columns that contain the answer data — not just the columns used for
   filtering. Look at the real examples: the referenced column is always the
   one whose values the LLM needs to read. If a golden example references
   only a generic placeholder (like {question}) in its aggregation step but
   the answer comes from a different column (like title, year, etc.), the LLM
   will not see that column's data and will fail to answer.

Output ONLY valid JSON:
{
  "candidates": [
    {"id": 1, "scores": {"syntax": N, "dynamic_safety": N, "pipeline": N, "join": N, "coverage": N, "string_safety": N, "context_completeness": N}, "total": N, "issues": "short summary of problems"},
    ...
  ],
  "winner": <id of best candidate>,
  "reasoning": "one sentence why winner is best"
}
"""


def critic_select(
    candidates: list[str],
    examples_text: str,
    dataset_desc: str,
    model: str = "gpt-5-mini",
) -> dict:
    """Evaluate N candidate reference docs and return the best one.

    Returns dict with keys: winner (1-based index), candidates (score details),
    reasoning.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    user_parts = []

    if examples_text:
        user_parts.append(
            "# Framework's Real-World Examples (AUTHORITATIVE syntax ground truth)\n"
        )
        user_parts.append(examples_text)

    user_parts.append(f"\n\n# Dataset Configuration\n{dataset_desc}\n")

    for i, cand in enumerate(candidates, 1):
        user_parts.append(f"\n\n# ===== CANDIDATE {i} =====\n{cand}\n")

    user_parts.append(
        f"\n\nEvaluate all {len(candidates)} candidates. Output JSON only."
    )

    user_msg = "\n".join(user_parts)
    print(f"[critic] evaluating {len(candidates)} candidates, "
          f"prompt {len(user_msg)} chars")

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": _CRITIC_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_object"},
    }
    if not model.startswith("o3") and "gpt-5" not in model:
        kwargs["temperature"] = 0

    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content.strip()

    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        print(f"[critic] {tokens} tokens")

    result = json.loads(raw)
    winner = int(result.get("winner", 1))
    print(f"[critic] winner = candidate #{winner}")

    # Print score summary
    for c in result.get("candidates", []):
        cid = c.get("id", "?")
        total = c.get("total", "?")
        issues = c.get("issues", "")
        mark = " ← WINNER" if cid == winner else ""
        print(f"  #{cid}: total={total}{mark}  {issues}")

    print(f"[critic] reasoning: {result.get('reasoning', '')}")
    return result


# ==============================================================================
# 5. CLI
# ==============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Generate LLM-friendly API reference from docs URL + dataset config"
    )
    parser.add_argument(
        "--doc-url",
        default=None,
        help="URL of the framework documentation (auto-detected from --backend if omitted)",
    )
    parser.add_argument(
        "--dataset-config",
        required=True,
        help="Path to dataset config JSON file (e.g. backends/mmqa.json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file path (default: backends/<backend>/reference_<dataset>.md)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="gpt-5-mini",
        help="LLM model for generation (default: gpt-5-mini)",
    )
    parser.add_argument(
        "--skip-crawl",
        action="store_true",
        default=True,
        help="Skip crawling and use cached docs (default: True; use --no-skip-crawl to force re-crawl)",
    )
    parser.add_argument(
        "--no-skip-crawl",
        action="store_true",
        help="Force re-crawl documentation even if cached",
    )
    # User-provided API signatures file
    parser.add_argument(
        "--signatures",
        default=None,
        help="Path to user-written API signatures file (markdown/text)",
    )
    parser.add_argument(
        "--backend",
        "-b",
        default="pz",
        help="Backend name — loads helpers/constraints from backends/<name>/ (default: pz)",
    )
    # Real-world examples input (mutually exclusive: URL or local path)
    ex_group = parser.add_mutually_exclusive_group()
    ex_group.add_argument(
        "--examples-url",
        default=None,
        help="GitHub tree URL for the framework's examples dir, "
        "e.g. https://github.com/lotus-data/lotus/tree/main/examples/op_examples",
    )
    ex_group.add_argument(
        "--examples-path",
        default=None,
        help="Local directory containing framework example .py files",
    )
    parser.add_argument(
        "--refresh-examples",
        action="store_true",
        help="Re-fetch examples from URL even if cached",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=3,
        help="Generate N candidates and use a critic LLM to select the best (default: 3)",
    )
    args = parser.parse_args()

    # Resolve defaults from _BACKEND_DEFAULTS
    defaults = _BACKEND_DEFAULTS.get(args.backend, {})

    if args.doc_url is None:
        args.doc_url = defaults.get("doc_url")
        if args.doc_url is None:
            parser.error(f"--doc-url is required (no default for backend '{args.backend}')")

    if args.signatures is None:
        sig_name = defaults.get("signatures")
        if sig_name:
            sig_path = str(Path("backends") / args.backend / sig_name)
            if os.path.exists(sig_path):
                args.signatures = sig_path

    if args.examples_url is None and args.examples_path is None:
        args.examples_url = defaults.get("examples_url")

    if args.no_skip_crawl:
        args.skip_crawl = False

    # Load and validate dataset config
    dataset_config = load_dataset_config(args.dataset_config)
    dataset_short = Path(args.dataset_config).stem  # e.g. "mmqa", "manymodalqa"
    print(f"Dataset: {dataset_config['name']}")
    print(f"  Sources: {list(dataset_config['data_sources'].keys())}")
    print(f"  Question types: {len(dataset_config['question_types'])}")

    # Default output path: backends/<backend>/reference_<dataset>.md
    if args.output is None:
        args.output = str(
            Path("backends") / args.backend / f"reference_{dataset_short}.md"
        )

    dataset_desc = format_dataset_config(dataset_config)

    # Crawl or load cached docs
    domain = _extract_base_domain(args.doc_url)
    cache_dir = _PROJECT_ROOT / ".doc_cache"
    cache_file = cache_dir / f"{domain}.md"

    if args.skip_crawl and cache_file.exists():
        print(f"Using cached docs from {cache_file}")
        doc_summary = cache_file.read_text(encoding="utf-8")
    else:
        raw_docs = crawl_docs(args.doc_url)
        if not raw_docs:
            print("ERROR: No documentation content fetched.")
            return

        doc_summary = summarize_docs(raw_docs, model=args.model)

        cache_dir.mkdir(exist_ok=True)
        cache_file.write_text(doc_summary, encoding="utf-8")
        print(f"  Cached summary to {cache_file}")

    # Load user-provided API signatures
    source_signatures = load_signatures(args.signatures) if args.signatures else ""

    # Load framework's real-world examples (URL or local path)
    examples_text = load_examples(
        url=args.examples_url,
        path=args.examples_path,
        refresh=args.refresh_examples,
    )

    # Generate reference(s)
    n = max(1, args.num_candidates)

    if n == 1:
        # Single generation — no critic needed
        reference = generate_reference(
            doc_summary,
            dataset_desc,
            source_signatures=source_signatures,
            examples_text=examples_text,
            model=args.model,
            backend=args.backend,
        )
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(reference)
        print(f"\nSaved to: {args.output}")
    else:
        # Multi-candidate generation + critic selection
        candidates = []
        out_dir = Path(args.output).parent
        out_stem = Path(args.output).stem
        out_suffix = Path(args.output).suffix or ".md"

        for i in range(1, n + 1):
            print(f"\n{'='*50}")
            print(f"Generating candidate {i}/{n}")
            print(f"{'='*50}")
            cand = generate_reference(
                doc_summary,
                dataset_desc,
                source_signatures=source_signatures,
                examples_text=examples_text,
                model=args.model,
                backend=args.backend,
            )
            candidates.append(cand)
            # Save each candidate for inspection
            cand_path = out_dir / f"{out_stem}_v{i}{out_suffix}"
            with open(cand_path, "w", encoding="utf-8") as f:
                f.write(cand)
            print(f"  -> {cand_path} ({len(cand)} chars)")

        # Run critic to select the best
        print(f"\n{'='*50}")
        print(f"Running critic on {n} candidates")
        print(f"{'='*50}")
        result = critic_select(
            candidates,
            examples_text=examples_text,
            dataset_desc=dataset_desc,
            model=args.model,
        )

        winner_idx = result.get("winner", 1)
        if winner_idx < 1 or winner_idx > n:
            print(f"[critic] invalid winner {winner_idx}, defaulting to 1")
            winner_idx = 1

        # Write winner to canonical output path
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(candidates[winner_idx - 1])
        print(f"\nWinner (candidate #{winner_idx}) saved to: {args.output}")

        # Clean up non-winner candidate files
        for i in range(1, n + 1):
            cand_path = out_dir / f"{out_stem}_v{i}{out_suffix}"
            if i != winner_idx and cand_path.exists():
                cand_path.unlink()
                print(f"  Deleted {cand_path}")
            elif i == winner_idx:
                print(f"  Kept {cand_path} (winner)")
        print(f"\nDone.")


if __name__ == "__main__":
    main()
