# QueryLane — Agent Guide (local-only, not committed)

> For AI coding agents working in this repo. Git-ignored, do not commit.
> Human onboarding: `README.md` + `GETTING_STARTED.md`.
> Roadmap: `TODO.md`, scores: `SCORES.md`, workflow: `CONTRIBUTING.md`.

## 1. What this project is

Cost-aware LLM query router. Each prompt is classified lexically (zero
tokens), then answered via the cheapest lane that can be correct:

`Rules/PAL` (0 tokens) -> `ONNX specialists` (0) -> `Local GGUF` (0) -> `Cloud Fireworks` (billed)

Core invariant: **escalate on doubt**. Cheap lanes return `""` when
uncertain and the task falls through to cloud. Never guess to save tokens.
Accuracy gate is 80%.

Metric: Fireworks token usage. Terse system prompts, no content-retries,
one call per task.

## 2. Repo layout

```
agent/            # runtime — keep package name `agent` (entrypoint compat)
  main.py         # entrypoint: /input/tasks.json -> /output/results.json
  router.py       # lexical classify() + route() -> (category, local|cloud)
  cloud.py        # Fireworks OpenAI-compatible client
  specialists.py  # ONNX SST-2 + NER, import-safe without numpy/onnxruntime
  local.py        # llama-cpp GGUF wrapper + calibration + answer_ok()
  pal.py          # program-aided math: safe AST eval of EXPR/UNIT
  prompts.py      # per-category Spec(system, max_tokens, effort)
tests/            # test_core + cloud, local calibration, deadline, PAL fuzz, secrets
scripts/          # check_secrets.py shared by pre-commit and CI
eval/             # judge.py, spec_precision.py, bench_local.py, tasks_dev.json
finetune/         # gen_data.py, data/*.jsonl, POD_INSTRUCTIONS.md
models/           # NOT in git — onnx + gguf weights live here
testio/input*/   # sample batches; testio/output*/ is git-ignored
Dockerfile*       # Dockerfile=cloud-only, .local/v10/v13/v14/v15/phase2=hybrid
pyproject.toml    # pkg `querylane`, extras: local, specialists, dev, finetune
requirements.txt  # runtime core source: openai>=1.40,<3 only
requirements.lock # pinned+hashed cloud image deps (pip --require-hashes)
requirements-hybrid.lock # pinned GGUF+ONNX deps for hybrid images
.github/workflows/ci.yml # pytest/coverage, pre-commit hooks, secret scan, docker build
.env.example      # env template — never commit real `.env`
```

Ignore list: `agent/__pycache__/`, `.venv/`, `build/`, `dist/`,
`*.egg-info/` — do not touch.

## 3. Runtime contract (agent/main.py)

- Input `TASKS_PATH` (default `/input/tasks.json`):
  `[{"task_id": "...", "prompt": "..."}, ...]`
- Output `RESULTS_PATH` (default `/output/results.json`):
  `[{"task_id": "...", "answer": "..."}, ...]`
- Every `task_id` always gets a string answer, even on failure.
- Global deadline `AGENT_DEADLINE` (default 480s, harness kills at 600s).
- `ThreadPoolExecutor(max_workers=AGENT_WORKERS default 4)` — do NOT use
  a `with` block (`__exit__` waits past deadline). Code uses
  `shutdown(wait=False, cancel_futures=True)` + `os._exit(code)`.
- Scheduling: cloud tasks first `(0,0)`, then local ordered by
  `_LOCAL_COST_ORDER`: math(0) < ner(1) < sentiment(2) < factual(3) <
  summarization(4) < logic(5).
- Multipart math (`pal.is_multipart()`) is forced to cloud.
- Output dir uses `os.path.abspath` before `makedirs` so bare
  `RESULTS_PATH="results.json"` works.

## 4. Router (agent/router.py) — 8 categories

`factual, math, sentiment, summarization, ner, code_debug, logic, code_gen`

Order matters (instruction verbs before content cues in quotes):
NER -> code_debug (code marker + debug regex) -> code_gen ->
summarization verb -> sentiment -> logic (if not numeric) ->
math (cue + >=2 numbers) -> logic fallback -> length-cue + len>200 ->
factual fallback (safest, cloud-routed).

`LOCAL_CATEGORIES` env (comma list) decides `local` vs `cloud`.
Empty = cloud-only. Unknown prompts -> `factual`.

## 5. Lanes in detail

1. **Sentiment specialist** (`specialists.sentiment_answer`): only if
   `available("sst2")`. Self-gating: hedges, unconfirmed two-sided contrast,
   non-endorsed quotes, low confidence -> `""`. No neutral class by design.
2. **NER specialist**: gated by `NER_SPECIALIST` (default `on`) +
   `available("ner")`. Maps PER/ORG/LOC/MISC to the six task types and
   escalates unless every token is confident and every capitalized span/date
   is covered. Output `Entity: Type` lines.
3. **Local GGUF** (`local.answer`): only if `ready()` (llama-cpp + GGUF
   file + warmup TPS passes `LOCAL_MIN_TPS` + per-category bar +
   `TIME_BUDGET` left). Math emits `EXPR:` then
   `pal.answer_from_expression()`. All answers pass `answer_ok()` else
   escalate. Never local: summarization/logic (bar 99.0).
4. **Cloud** (`CloudClient.answer`): terse prompts from `prompts.SPECS`,
   `temperature=0`, `reasoning_effort="none"` via `extra_body` (biggest
   saver), double budget `(max_tokens, max_tokens*4)`, model fallback via
   `MODEL_PREFERENCE` (kimi preferred: ~54 overhead vs minimax ~163).
   Only transient retries (connection/timeout/5xx/429); 400 with
   `reasoning_effort` -> retry once without it. Strips `<think>` blocks.
   `strip_instruction()` only for exact sentiment/NER wrappers.

Router confidence: `route_with_confidence()` forces cloud below
`ROUTER_MIN_CONFIDENCE` (default `0.70`); `route()` keeps the 2-tuple API.

## 6. Env vars (see .env.example + code)

- `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL`, `ALLOWED_MODELS`: required,
  harness injects; never hardcode/commit.
- `TASKS_PATH` default `/input/tasks.json`, `RESULTS_PATH` default
  `/output/results.json` (bare filename supported).
- `AGENT_WORKERS` default `4`, `AGENT_DEADLINE` default `480`,
  `LOCAL_CUTOFF` default `150` (don't start local when close).
- `LOCAL_CATEGORIES` default `""` (e.g. `math,ner,factual`).
- `LOCAL_MODEL_PATH` default `/app/models/model.gguf`,
  `LOCAL_TIME_BUDGET` default `300`, `LOCAL_MIN_TPS` default `0.4`.
- `NER_SPECIALIST` default `on` (set `off` to disable),
  `NER_MODEL_DIR`/`SST2_MODEL_DIR` default `/app/models/ner|sst2`.
- `ROUTER_MIN_CONFIDENCE` default `0.70`; `NER_MIN_CONFIDENCE` default
  `0.85`, `NER_MIN_MARGIN` default `0.05`, `NER_COMPLETENESS_GUARD` default `on`.
- `AGENT_DEBUG=1` enables per-call token logs.

## 7. Common commands

```bash
python -m venv .venv
# windows: .venv\Scripts\activate | linux: source .venv/bin/activate
pip install -e .                         # core (cloud-only)
pip install -e ".[specialists]"          # numpy, onnxruntime, tokenizers
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install -e ".[dev]"                  # pytest, ruff
pip install -e ".[finetune]"             # transformers, trl, peft, datasets, accelerate

python -m agent.main                     # uses TASKS_PATH / RESULTS_PATH
querylane                                # console script, same entrypoint
TASKS_PATH=testio/input/tasks.json RESULTS_PATH=/tmp/results.json python -m agent.main
AGENT_DEBUG=1 python -m agent.main       # token logs

pytest -v                                # or: python -m unittest discover -s tests -v
pytest --cov=agent --cov-report=term-missing
pytest tests/test_core.py -v
ruff check .
ruff check --fix .
pre-commit run --all-files               # ruff + secret scan
python scripts/check_secrets.py --all
python -m eval.spec_precision
python -m eval.bench_local

docker build -t querylane .              # cloud-only (runs as uid 10001)
docker build -f Dockerfile.local -t querylane-local .
# Regenerate locks:
# uv pip compile requirements.txt --python-version 3.11 \
#   --python-platform x86_64-unknown-linux-gnu --generate-hashes -o requirements.lock
```

## 8. Coding conventions

- `ruff`: line-length 100, target py310, rules E,F,W (E501 ignored).
  Run `ruff check .` before any PR.
- `snake_case` funcs/vars, `PascalCase` classes, `UPPER_SNAKE` consts,
  `_leading_underscore` private. Google-style docstrings + type hints.
- Router/prompts: lexical, terse, precision-over-coverage. New regexes
  need word boundaries (see `uncomfortable` bug) + regression tests.
- `specialists.py` must stay import-safe without numpy
  (`np=None` -> `available()==False`).
- `pal.safe_eval`: AST whitelist only (`+ - * / // % **`,
  `ceil floor round abs min max sqrt`). Reject bools, non-finite, huge
  exponents (>100), long exprs (>300 chars), out-of-range (>1e15).
- Never add content-based cloud retries or batching (measured net loss
  at group size 2-3). See SCORES.md for A/B history.
- Never commit: `.env`, `*.gguf`, `*.onnx`, `testio/output*/`,
  `eval/results_*.json`, `source/`. The pre-commit/CI secret gate enforces this.
- Keep Dockerfiles on the pinned base digest, as uid 10001, and on the
  lockfiles; regenerate locks instead of hand-editing them.

## 9. Pitfalls recorded in code

- `response.choices == []` -> return `""` (partially handled, see TODO).
- `reasoning_effort` proxy 400 -> retry with `effort=None`, then next model.
- Local llama.cpp context is not thread-safe -> guarded by `_lock`.
- Local cap `min(cap, max(24, tps*75))` so one gen never blows budget.
- NER country/doc mislabels fixed in `local.normalize()`
  (`Organization` -> `Location`/`Event`).
- Multipart-math regex needs a second interrogative (`and what/how...`
  or `?...?`); bare `and the` prose must NOT trigger (v16 regression).
- Dev judge (`eval/judge.py`) is LLM-based, non-deterministic.
- `train_all.jsonl` vs `train_round2.jsonl` overlap, needs dedup (TODO P1).

## 10. How to work as an agent here

1. Read TODO.md P0/P1 before changing behavior; smallest token-safe fix.
2. Repro: `python -c "from agent.router import classify; print(classify('...'))"`.
3. Add/extend the relevant `tests/test_*.py`, run `pytest` + `ruff check .`.
4. Lane changes must escalate with `""` -> cloud, never raise.
5. Deps: cloud-image needs go in `requirements.txt`; optional go in
   `pyproject.toml` extras. Don't add unneeded deps.
6. Don't rename `agent/` package, `TASKS_PATH`/`RESULTS_PATH` contract,
   or the output schema.
7. Update TODO.md/SCORES.md only when asked; keep this file local.

## 11. Quick pointers

- New category: `router.py` (regex+order) -> `prompts.py` (Spec) ->
  `main.py` (lane wiring) -> `tests/test_core.py` + `eval/tasks_dev.json`.
- Cloud cost: `prompts.SPECS[*].max_tokens` + `system` (every token billed).
- Local speed: `local.py` `_CATEGORY_MIN_TPS`, `TIME_BUDGET`,
  `_MAX_TOKENS`, `_LOCAL_SYSTEM`/`_LOCAL_FEWSHOT`.
- Debug: `AGENT_DEBUG=1`, `route(prompt)`, `eval/spec_precision.py`.


