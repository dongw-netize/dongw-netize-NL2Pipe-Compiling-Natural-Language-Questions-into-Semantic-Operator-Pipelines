# NL2Pipe: Compiling Natural-Language Questions into Semantic Operator Pipelines

NL2Pipe is a **backend-agnostic compiler** that turns a natural-language
question over heterogeneous data (tables, text passages, images) into an
executable **semantic-operator pipeline**. It treats LLMs as compiler stages
rather than end-to-end answer generators: it first *plans* what data
operations are needed, then *generates code* for a chosen execution engine.

This repository contains the code, prompts, and analysis scripts for the
NL2Pipe paper.

---

## How it works

NL2Pipe compiles a question in three phases (see Figure 1 in the paper):

1. **Phase A — Query–Data Linker.** Grounds the question's entities against
   the actual data and discovers *bridge entities* (values not stated in the
   question but needed to retrieve the answer), verifying each against the
   text passages. Output: grounded entities + verified bridges.
2. **Phase B — Planner.** Emits a backend-agnostic **ActionPlan**: a short
   sequence of `filter` / `join` / `aggregate` steps with natural-language
   predicates. No backend API is referenced at this stage.
3. **Phase C — Code Generator.** Compiles the ActionPlan into executable code
   for a target backend, using an auto-generated reference document as the
   system prompt.

### Supported backends

| Backend | Framework | Execution model | Operators |
|---|---|---|---|
| **[Palimpzest](https://palimpzest.org/)** | custom `Dataset` objects | lazy (build DAG, then `.run()`) | `sem_filter`, `sem_join`, `sem_agg` |
| **[LOTUS](https://github.com/lotus-data/lotus)** | pandas DataFrame extensions | eager | `sem_filter`, `sem_join`, `sem_agg` |
| **[Nirvana](https://github.com/JunHao-Zhu/nirvana)** | functional API (`nv.ops.*`) | eager | `filter`, `join`, `reduce` |

A new backend is added by implementing the adapter interface in [`backends/`](backends/).

### Baselines

`Naive` (single-shot codegen), `Hardcoded` (fixed per-question-type
templates), `CodeTree` (tree-structured search), `Codex (model)` (single-shot
with `gpt-5.1-codex-mini`), and `Codex (agent)` (the official OpenAI Codex CLI
agent). See the paper for details.

---

## Repository layout

```
method/                    # ── the NL2Pipe compiler (the method) ──
  smart_mapper.py            # 3-phase compiler (Linker / Planner / CodeGen)
  optimizer.py               # mapper entry / orchestration
  pz_compiler.py             # Palimpzest dataflow helpers
  naive_baseline.py          # official-doc loaders + Naive system prompt
    lotus_/nirvana_*.py        (reused by the compiler for Phase-C prompts)
  gen_reference.py           # offline: generate backend reference documents
  gen_dataset_config.py      # offline: derive dataset configs from raw files
evaluation/                # ── benchmarks, baselines, analysis ──
  benchmarks/                # one runnable module per (backend, dataset) cell
  analysis/                  # scripts that produce the paper's tables & figures
  codetree_baseline.py       # CodeTree baseline (+ lotus_/nirvana_ variants)
  codex_baseline.py          # Codex (model) single-shot baseline
  codex_official_runner.py   # Codex (agent) baseline (drives the Codex CLI)
backends/                  # per-backend adapters + auto-generated reference docs
  pz/ lutos/ nirvana/        reference_<dataset>.md, configs
run_all_benchmarks.sh      # run all 15 (backend, dataset) cells sequentially
```

> **Not included:** datasets (`data/`), run logs and result checkpoints
> (`logs/`), the Python environment, and API keys — see *Data* and *Setup*.

---

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set your API key (used by the LLM compiler and the semantic operators):

```bash
echo "OPENAI_API_KEY=sk-..." > .env
```

On first run, the official backend documentation is fetched automatically and
cached under `.doc_cache/` (git-ignored); no manual setup is needed.

### Data

The benchmark datasets are **not** shipped with this repo. Download them from
their original sources and place them under `data/` following the paths
referenced in `benchmarks/`:

- [MMQA / MultiModalQA](https://github.com/allenai/multimodalqa)
- [ManyModalQA](https://github.com/mahaibo/ManyModalQA)
- [HybridQA](https://github.com/wenhuchen/HybridQA)
- [HotpotQA](https://hotpotqa.github.io/)
- [TAT-QA](https://github.com/NExTplusplus/TAT-QA)

---

## Running

Run one (backend, dataset) cell:

```bash
python -m evaluation.benchmarks.abacus_mmqa       # Palimpzest × MMQA
python -m evaluation.benchmarks.lotus_tatqa       # LOTUS × TAT-QA
python -m evaluation.benchmarks.nirvana_hotpotqa  # Nirvana × HotpotQA
```

Run all 15 cells (resumable):

```bash
bash run_all_benchmarks.sh
START_FROM=lotus_mmqa bash run_all_benchmarks.sh        # resume midway
```

Each run writes per-question results to
`logs/gpt-5-mini/<Dataset>/<bench>_checkpoint_gpt-5-mini.jsonl`.

### Codex (agent) baseline

`evaluation/codex_official_runner.py` drives the official OpenAI Codex CLI as an agentic
baseline. It additionally requires the Codex CLI binary on `PATH`
(`export CODEX_BIN=$(which codex)`) and its own auth. See the file's docstring.

---

## Reproducing the tables and figures

Once the benchmark checkpoints exist, the scripts in [`evaluation/analysis/`](evaluation/analysis/)
regenerate the paper's tables and figures, e.g.:

```bash
python -m evaluation.analysis.make_table_efficiency_final     # efficiency table
python -m evaluation.analysis.make_pareto_figure_new_codex    # quality–cost figure
```

---

## Offline bootstrap (one-time per backend × dataset)

```bash
python -m method.gen_dataset_config    # derive the dataset config from raw files
python -m method.gen_reference         # generate the Phase-C reference documents
```

The generated `backends/*/reference_<dataset>.md` files are checked in, so this
step is only needed when adding a new dataset or backend.

---

## Dependencies & acknowledgements

NL2Pipe builds on three semantic-operator backends, used as installed
dependencies (not redistributed in this repository):

- **Palimpzest** — MIT License ([palimpzest.org](https://palimpzest.org/))
- **LOTUS** — Apache License 2.0 ([lotus-data/lotus](https://github.com/lotus-data/lotus))
- **Nirvana** — MIT License ([JunHao-Zhu/nirvana](https://github.com/JunHao-Zhu/nirvana))

## License

This project is released under the [MIT License](LICENSE).
