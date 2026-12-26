# Interactive GPU checks for Sol

This is an opt-in exception to the manual execution policy. Stephan starts and owns a dedicated interactive Slurm allocation and gives Sol the current job ID, SSH alias, tmux pane ID, session identifier and share path. The permission ends with that listener or on revocation. No permission transfers automatically to a new session. Without an explicit handoff, follow [manual checks](../../MANUAL_CHECKS.md).

## Stephan — set up once

Use a private, trusted directory accessible on both Windows and the container. The snapshot contains source code. Ensure other users cannot modify the listener, read private code or forge results. From the local repository root, copy only the [listener script](interactive_gpu.py) to the shared directory. Use the same script version on both ends. Substitute your actual NAS paths.

```powershell
$root = 'Y:\stephan\repositories\lightstream\.verification\fp64'
New-Item -ItemType Directory -Force -Path $root | Out-Null
Copy-Item planning/refactor/interactive_gpu.py $root
Get-FileHash "$root\interactive_gpu.py" -Algorithm SHA256
```

From the SSH login shell, identify the dedicated pane with `tmux list-panes -s -t agent -F '#{pane_id} #{pane_current_command}'`. Start your usual interactive Enroot job there, or use your existing idle job. Don't share this pane with other commands while the listener is running.

## Stephan — each allocation

In the container, compare the SHA256 printed below with the Windows hash before launching the listener. Use the preconfigured Python 3.12+ environment, one visible CUDA device and a writable local /tmp. No installs.

```bash
root=/data/pathology/projects/stephan/repositories/lightstream/.verification/fp64
sha256sum "$root/interactive_gpu.py"
```

```bash
/usr/bin/python -I "$root/interactive_gpu.py" listen "$root"
```

Wait for `LS_READY <job> <session>`. Send the following to Sol with the actual values. Keep the session identifier private. Detach with Ctrl+B then D. Type `stop` at the idle listener to end authorization. Release the Slurm allocation yourself when finished.

```text
I authorize only Sol to use planning/refactor/interactive_gpu.py send for
the two reviewed FP64 CUDA checks in this allocation. Read the interactive
GPU guide. Host <SSH alias>, pane <%ID>, Windows share <root>, ready line
<LS_READY job session>. Start with one smoke run on the latest reviewed
integrated refactor SHA. Then use the milestone rules. Record results
by SHA, continue independent work and never poll in a loop. No NATTEN,
CPU models, new allocations, arbitrary shell commands or worker access.
```

## Sol — dispatch and reconcile

- Confirm the exact approved pane, job and identifier. Use only the sender below. Never attach, inject shell commands, submit jobs or change the environment. The identifier prevents stale sends. SSH and private share permissions provide access control.
- Use only reviewed commits on the fetched `origin/refactor`. Inspect the two test definitions, helper, fixtures and device placement for changes before dispatch. The snapshot runs Python code with the allocation owner's permissions. Stop if untrusted, missing, no longer FP64 or able to execute a model on CPU.
- After the first successful smoke run, use this same pair for relevant model milestones T19, T22/T23, T29/T30, T33/T35, T40, T47 and T48. Combine pending checkpoints on one latest relevant revision. An initial failure needs investigation before further runs. Keep other checks manual. Each result applies only to its tested SHA.
- In Windows PowerShell from the local repo root, use the actual values supplied by Stephan. Use a mapped share visible to the sender. The command creates an archive, checks the listener before and after transfer and returns after sending. It never waits for pytest.

```powershell
$root = 'Y:\stephan\repositories\lightstream\.verification\fp64'
$job = '<job>'
$sha = '<full integrated SHA>'
python planning/refactor/interactive_gpu.py send $root '<SSH alias>' '%<pane-number>' $job '<session>' $sha
```

Read once at the next natural checkpoint or on resume. Check #373 for previous attempts before sending. Use the original job and SHA to read results even after allocation expiry.

```powershell
Get-Content -Raw "$root\$job\$sha\summary.json"
```

A missing summary means pending or interrupted. A successful send alone proves nothing about execution. If busy, offline, expired or interrupted, keep the check unverified and continue independent work. Never automatically retry a staged SHA or delete it. Ask Stephan to review incomplete requests. Keep machine identifiers, paths and full logs out of public issues.

## Coverage and limits

Only `test_shifted_residual_matches_native` and `test_root_convolution_gradients` in [the reference tests](../../tests/equivalence/test_reference.py) run. These exercise CUDA FP64 outputs and gradients. They do not establish full suite, NATTEN, cache, distributed or performance parity. Do not expand the allowlist without Stephan's agreement.

One request runs at a time. The listener copies the archive to temporary storage, verifies SHA256 and checks imports and CUDA before pytest. The preflight has a 60-second timeout and pytest a 10-minute timeout. A pass requires exit zero and both named cases with no skips or errors. Report the short diagnostic first. Inspect only relevant excerpts from `pytest.log` or `report.xml` when needed. Follow the [regression procedure](orchestration.md#owner-checkpoints-and-regression-handling). The listener removes its temporary directory. Archives and reports stay on the NAS for Stephan to manage. No background agent or automatic wake-up is installed.
