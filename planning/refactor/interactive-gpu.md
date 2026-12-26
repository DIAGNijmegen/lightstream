# Interactive GPU checks for Sol (v2)

Stephan owns the allocation. Only Sol may dispatch the eight fixed groups below, and only after Stephan supplies a fresh v2 handoff. Terra and reviewers never run tests. This narrow exception supersedes the manual-only default. It excludes NATTEN, CPU neural network execution, builds, installs, training, arbitrary remote commands and new allocations. Results never gate unrelated work.

## Start or upgrade the listener

Use a private share trusted by both machines. Anyone able to change the listener or reviewed code could affect execution with the allocation owner's permissions. Keep hostnames, job IDs, paths and session details out of GitHub. From the repository root in PowerShell, stage the [runner](interactive_gpu.py) once per version. Skip copying if the matching v2 file is already staged.

```powershell
$root = 'Y:\stephan\repositories\lightstream\.verification\fp64'
New-Item -ItemType Directory -Force -Path $root | Out-Null
Copy-Item planning/refactor/interactive_gpu.py "$root\interactive_gpu_v2.py"
Get-FileHash "$root\interactive_gpu_v2.py" -Algorithm SHA256
```

Use a dedicated tmux pane. Identify its ID from the login shell with `tmux list-panes -s -t agent -F '#{pane_id} #{pane_current_command}'`. Start your usual interactive Enroot allocation or reuse the existing one. At an idle v1 or v2 listener type `stop` and press Enter. Wait for Bash. Keep the allocation and tmux session open. The old listener cannot accept v2 requests.

```bash
root=/data/pathology/projects/stephan/repositories/lightstream/.verification/fp64
sha256sum "$root/interactive_gpu_v2.py"
```

Compare the hash against the trusted copy, then launch with Python 3.12+, one visible CUDA device, PyTorch, NumPy, pytest and writable node-local scratch.

```bash
/usr/bin/python -I "$root/interactive_gpu_v2.py" listen "$root"
```

Wait for `LS2_READY <job> <session> <fingerprint>`. Give the current Sol session this message with the actual values. Detach with Ctrl+B, D. To revoke access, type `stop` at the idle listener. Release the allocation yourself when finished.

```text
I authorize Sol only to use the v2 allowlist in planning/refactor/interactive-gpu.md
for this listener. Host <SSH alias>, pane <%ID>, Windows share <root>,
ready line <LS2_READY job session fingerprint>. Read the updated guide.
Start with smoke once at the latest reviewed compatible integrated SHA.
After a pass, use the change-based groups and budgets. No NATTEN, CPU
models, worker access, arbitrary commands, installations or other jobs.
Do not poll or retry. Keep results separate from implementation status.
```

## Choosing one group

The [runner](interactive_gpu.py) defines exact pytest node IDs. The limits below cover pytest. Preflight has a separate 60-second timeout. Groups run serially, never in the background on a second GPU. Count one pytest item per image and family even when two tile sizes share a reference.

| Group | Items | Limit | Use |
|---|---:|---:|---|
| `smoke` | 2 | 30 s | Initial check, then small shared engine changes |
| `geometry` | 10 | 120 s | Data only, no model execution. T08–T19 bindings, planning, ownership and diagnostics |
| `layers` | 8 | 120 s | Convolution geometry, installation and restoration changes |
| `networks` | 5 | 120 s | Residual forward and replay changes, including T30 and T32–T35 |
| `reducers` | 5 | 120 s | Masked mean and reducer replay changes |
| `regression` | 16 | 300 s | Shared planning or cross-cutting changes, T22/T23 and T47 |
| `preparation` | 4 | 120 s | Separate owner-approved CUDA metadata comparison at T22. One dispatch after a fresh handoff. |
| `full` | 36 | 600 s | T48 or a specifically requested broad check of this allowlist |

`full` keeps its 36 original cases. It excludes `preparation`. The `preparation` group uses FP64 CUDA to check public structure, mask identity, payload order and spatial sizes for two model variants at tile widths 8 and 12. It runs only the four explicit parameter variants, without a CPU fallback. A skip leaves the result unverified. Restart the updated listener in the existing allocation and provide a fresh v2 handoff before sending it. The standalone group does not replace numerical equivalence checks.

Model cases use FP64 CUDA. CPU-safe cases only examine data and metadata. No NATTEN, compilation, performance, distributed, real production network or blanket cache coverage is implied. Keep gaps in [manual checks](../../MANUAL_CHECKS.md). A changed helper may affect multiple groups. Use the smallest relevant one or combine related milestones on a single SHA. Skip docs and other changes with no runtime impact. Do not follow a broad pass with a covered subset. Only change the allowlist with Stephan's agreement.

## Dispatch and results

1. Read the checkpoint in #373. Confirm the trusted live session, fetch origin/refactor and inspect relevant changes to the chosen tests, helpers, fixtures, plugins and model paths. Require reviewed integrated code including v2. Stop on CPU fallback risk or an incompatible selection. Never use an arbitrary branch or an unreviewed archive.
2. Run the sender from the local repo root with Python 3.10+, mapped share, Git and OpenSSH. Use only actual values supplied by Stephan. Do not use shell injection or tmux keystrokes outside this sender.

```powershell
$root = 'Y:\stephan\repositories\lightstream\.verification\fp64'
$sha = '<40-character integrated SHA>'
$group = 'smoke'
python planning/refactor/interactive_gpu.py send $root '<SSH alias>' '%<pane-number>' '<job>' '<session>' $sha $group
```

3. Continue other work. Check once at the next natural checkpoint, integration or resume. No waiting, periodic status calls, log streaming or automatic resends. For an outstanding result with no independent work, leave a checkpoint and end the turn. No automatic wake-up is installed.

```powershell
$fingerprint = '<fingerprint from LS2_READY>'
Get-Content -Raw "$root\v2\$fingerprint\$sha\$group\summary.json"
```

4. Match the SHA, group, expected selection and environment to the request. Record a concise result in #373. The fingerprint includes the runner (including group configuration), Python, NumPy, pytest, torch, CUDA and GPU model. A directory for that fingerprint, SHA and group prevents repeat dispatch across sessions. A missing summary indicates pending or interrupted work. An abandoned staging directory needs owner review. Never delete or bypass it. Use a fresh handoff after expiry or revocation.

5. Only complete, zero-exit, matching selections with zero skips pass. Read at most three failure summaries, then the relevant excerpt from pytest.log or report.xml if needed. No automatic infrastructure retries. A transient failure allows one owner-approved recovery. No numerical retries on unchanged code. At most one focused correction and a single rerun on its new reviewed SHA per failure. Escalate persistent discrepancies to Stephan. Follow the [regression procedure](orchestration.md#owner-checkpoints-and-regression-handling). No automatic tolerance changes.

## Numerical interpretation

The matrix uses fixed inputs and upstream gradients. For eligible weight failures it permits a single diagnostic replay per failing item inside the group timeout. It uses the [existing probe](../../examples/tiling/_probes.py) to compare aligned products and accurate sums. See [the numerical guide](../../tests/README.md#fp64-verification) for interpretation. A likely rounding explanation is still a failed assertion. The listener writes its summary last, keeps reports and archives on the private share and removes local temporary files.
