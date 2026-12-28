# Model and token checks

Use a local Python 3.10+ interpreter from the checkout root. The [read-only report](../../tools/codex_usage.py) uses the standard library and local Codex JSONL logs. It imports no Lightstream code. It reads session headers to find the tree and prints IDs, agent paths, models and counters only. Keep the report private. This administrative check grants no permission to run tests or models.

```powershell
python -I -B tools/codex_usage.py --list
python -I -B tools/codex_usage.py <root-thread-id>
python -I -B tools/codex_usage.py <child-thread-id> --expect gpt-6.1-terra
```

Replace angle-bracket arguments. The list shows roots created in this checkout, newest IDs first. Use a known thread ID directly for another worktree. A unique prefix works. Use `--home` for another local Codex data directory. The report includes explicitly spawned descendants and resumed files. It excludes automatic permission reviewers and unrelated sessions. Check each worker by ID, even if its path includes Terra. The last command checks only that child and exits nonzero for missing, mixed or mismatched observed models. Check the exit status before dispatching. If the record is unavailable use authoritative runtime metadata or hold the task. This is a point-in-time audit, not a platform model lock.

Each distinct response contributes fresh input, cached input and output once. Reasoning is already part of output. Missing files, older log formats, unrecorded workers and separate manual chats can leave gaps. No local token report establishes the actual credit bill. Avoid rescanning the entire tree on every action. Use one model check per new worker when needed and compare milestone totals by subtraction.

## Compact checkpoint

Use one small JSON block in the existing tracker checkpoint. Keep the latest state here and leave detailed evidence on each PR. For maintenance without a tracker use a local handoff in chat. Do not publish local thread identifiers, private paths, credentials, listener details or usage logs.

```json
{"base":"<integrated SHA>","guide":"<reviewed SHA>","active":[],"reviews":[],"blocked":[],"next":[],"verification":[],"usage":"unknown"}
```

For active entries record task, role, requested and observed model, branch, head, owned paths and next action. For reviews include the PR, reviewed SHA and unresolved findings. For verification include group, SHA, status and outstanding owner checks. Use aggregate usage only when appropriate. Keep the checkpoint under about 300 words and link longer evidence. Verify current claims and changes before acting on it. If missing or stale, reconstruct from GitHub and Git.

## Change coordinators

Stop new dispatches, settle or explicitly hand off active claims and preserve local edits. Record the checkpoint, then stop the old coordinator. Open a fresh Sol chat on the current refactor checkout and use [Resume Sol](prompts/resume.md). Confirm outstanding workers before reassigning. A new coordinator needs fresh explicit listener authorization. No listener restart is needed solely for a chat change.
