# Running Lightstream checks yourself

Stephan runs these commands manually. Sol and Terra write tests and review code. Pending runs do not block implementation. **Never run neural networks on CPU, including NATTEN.** Use the exact test IDs below. Stop if a command fails or a required GPU is missing.

## Which checks should I run?

| When | Section | Evidence |
|---|---|---|
| Quick check on a laptop | 1–2 | Installation, registry behavior and planning links |
| Engine or gradient changes | 3 | CUDA precision and backward replay |
| Attention changes | 4 | Real NATTEN forward, gradients and optimizer step on CUDA |
| Packaging or documentation changes | 5 | Wheel, source archive and strict MkDocs site |
| Reporting back to Sol | 6 | Revision, commands, results and failures |

These examples match [refactor at b8586a4](https://github.com/DIAGNijmegen/lightstream/tree/b8586a48339ad0f0db815c1a90921b5ece5a8a30). For a later revision, check the current test source and [pytest configuration](pytest.ini) before broadening the selection. If a test moved, ask Sol for its replacement ID and device behavior.

### What about GitHub Actions?

At this revision [the workflow](.github/workflows/run_test.yaml) ignores PRs targeting `refactor` and has no manual dispatch trigger. Run checks on your machine or GPU allocation. No Actions button is needed. The workflow contains two jobs. Neither builds the distribution or the documentation.

- The historical CPU job uses Python 3.8 and unrestricted pytest. [Lightstream requires Python 3.10+](pyproject.toml). The current suite includes CPU model tests. Avoid bare pytest, `make tests` and the full test directory.
- The GPU job selects the entire attention test file. Some tests create model inputs on CPU even with CUDA visible. The strict NATTEN environment flag checks backend availability but does not move tensors. Section 4 covers one real CUDA case, **not the full CI suite**.
- Only `cuda_integration` is registered at this revision. Do not assume future `cuda` or `natten` markers work yet. A marker alone does not enforce device placement.

## 1. Prepare a separate checkout

Keep Sol's working directory untouched. From an existing clone, run this once per machine. Choose a new directory if the example path already exists.

```sh
git fetch origin refactor
git worktree add --detach ../lightstream-checks origin/refactor
cd ../lightstream-checks
git rev-parse HEAD
git status --short
```

For later runs in the checks checkout, inspect `git status --short` first. Preserve any local edits. Fetch again and use `git switch --detach origin/refactor` for the latest integrated version, or `git switch --detach <commit-SHA>` with the actual SHA from Sol. Record the SHA before running anything.

Run all remaining commands from the **checks checkout root**. Use Python 3.12 if available. The examples below assume the activated environment's interpreter is named `python`.

**Windows PowerShell**

```powershell
py -3.12 -m venv ..\lightstream-checks-venv
..\lightstream-checks-venv\Scripts\Activate.ps1
```

If the Windows launcher is absent, use `python -m venv ..\lightstream-checks-venv` with a supported interpreter. If activation is restricted, use the environment's `Scripts\python.exe` explicitly.

**Linux / Bash**

```bash
python3.12 -m venv ../lightstream-checks-venv
source ../lightstream-checks-venv/bin/activate
```

Create the environment once. Reactivate it in each new terminal. On a GPU machine use a CUDA-enabled PyTorch build compatible with your driver before installing Lightstream. For NATTEN use the separate setup in section 4.

```sh
python --version
python -m pip install -e . pytest numpy PyYAML
python -m pip check
```

## 2. Quick non-model checks

These registry cases look up operator types without executing a network. The planning validator checks the handoff files and dependency graph, not model correctness or live GitHub status.

```sh
python -m pytest -ra -v tests/preparation/test_registry.py::test_exact_inherited_and_ambiguous tests/preparation/test_registry.py::test_copy_replacement_and_atomic_bulk tests/preparation/test_registry.py::test_decorators_and_separate_target_kinds
python planning/refactor/validate.py
```

Expect three passing cases and a validator summary. This is a focused selection. Do not report the entire suite as passing.

## 3. CUDA engine check

Run inside a GPU allocation. Repeat this preflight in every new GPU environment, including after installing NATTEN.

```sh
nvidia-smi
python -c "import torch, sys; print(torch.__version__, torch.version.cuda); sys.exit('STOP: CUDA unavailable') if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0))"
```

**Stop unless a CUDA device name is printed.** CUDA visibility alone cannot make arbitrary tests GPU-only. The selected case explicitly places its module and inputs on CUDA.

```sh
python -m pytest -ra -v tests/engine/test_engine_config_cache.py::test_backward_replay_uses_autocast_only_for_low_precision
```

Expect a float32 case and a bfloat16 case. Unsupported bfloat16 can skip. Record the skip separately.

## 4. Real NATTEN on CUDA

Use a separate Linux GPU environment with Git and a compatible CUDA build toolchain. The `nat` extra pins PyTorch and a NATTEN source revision. Installation may compile CUDA extensions and change the installed torch version. Reuse an existing compatible environment if available.

```bash
python3.12 -m venv ../lightstream-nat-venv
source ../lightstream-nat-venv/bin/activate
python -m pip install -e '.[nat]' pytest numpy timm
python -m pip check
```

Repeat the **CUDA preflight in section 3**. Stop on failure. Then check the installed backend and run only the explicit [GPU smoke case](tests/layers/test_natten_gpu_smoke.py).

```bash
python -c "import natten; print(natten.__version__)"
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
```

For an already configured PowerShell GPU environment, restore the previous flag after the run.

```powershell
$previous = $env:LIGHTSTREAM_REQUIRE_NATTEN
try {
    $env:LIGHTSTREAM_REQUIRE_NATTEN = '1'
    python -m pytest -ra -v tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
} finally {
    $env:LIGHTSTREAM_REQUIRE_NATTEN = $previous
}
```

Expect one pass. The case checks CUDA at the attention boundary, compares full and streamed outputs, input and parameter gradients, and updated weights. A missing backend, incompatible version, skip or missing test ID leaves this check unverified. Do not retry on CPU or substitute the entire attention file.

## 5. Packaging and docs

Return to the general environment from section 1. Install the optional tools once.

```sh
python -m pip install -e ".[docs]" build
python -m pip check
python -m build --outdir ../lightstream-check-artifacts
python -m mkdocs build --strict --site-dir ../lightstream-check-site
```

Look for a new wheel and source archive in `../lightstream-check-artifacts` and a successful strict build with `../lightstream-check-site/index.html`. Check command exit codes to avoid mistaking older artifacts for a successful build. Neither command publishes anything. For an optional browser preview run `python -m mkdocs serve` and stop it with Ctrl+C.

## 6. Send results to Sol

Use `-ra` for skip and failure reasons. Add `--junitxml=../lightstream-results.xml` to an individual pytest invocation to save a report. Use a distinct filename per run. A zero exit code can include skips. Zero tests collected is not a pass.

```text
Owner verification for <task or PR>, refactor SHA <git rev-parse HEAD>
Machine / OS / Python / torch / CUDA / GPU / NATTEN:
Exact command:
Passed / failed / skipped / unrun:
First failure and traceback or report path:
Please record this against the tested revision and triage any defect.
Continue unrelated implementation without waiting for further runs.
```

Keep full logs locally. Send Sol the relevant failure and revision first. For the broader project see [tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373).
