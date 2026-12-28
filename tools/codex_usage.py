"""Read local Codex usage records without running Lightstream or contacting a service."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys


def index(home):
    """Index session headers only. A resumed thread may span several files."""
    headers = {}
    files = defaultdict(list)
    children = defaultdict(set)
    for folder in ("sessions", "archived_sessions"):
        for path in (home / folder).rglob("*.jsonl"):
            try:
                with path.open("rb") as stream:
                    row = json.loads(stream.readline())
            except (OSError, ValueError):
                print("Unreadable session header skipped.", file=sys.stderr)
                continue
            if row.get("type") != "session_meta":
                continue
            meta = row["payload"]
            key = meta.get("id")
            if not key:
                continue
            source = meta.get("source")
            subagent = source.get("subagent") if isinstance(source, dict) else None
            if subagent is not None:
                # Other sources include automatic permission reviews, outside the team.
                if not isinstance(subagent, dict) or "thread_spawn" not in subagent:
                    continue
                spawn = subagent["thread_spawn"]
                parent = meta.get("parent_thread_id") or spawn.get("parent_thread_id")
                if parent:
                    children[parent].add(key)
            files[key].append(path)
            name = meta.get("agent_path") or ("child" if subagent is not None else "root")
            headers.setdefault(key, (name, meta.get("cwd", "")))
    return headers, files, children


def usage(key, paths, seen):
    """Count each response once, ignoring cumulative counters and forked history."""
    counts = Counter()
    models = set()
    for path in sorted(paths):
        with path.open("rb") as stream:
            for line in stream:
                if b'"token_usage_record"' not in line:
                    continue
                try:
                    row = json.loads(line)
                    if row["type"] != "token_usage_record":
                        continue
                    data = row["payload"]
                    if data["thread_id"] != key or data["response_id"] in seen:
                        continue
                    tokens = data["usage"]
                    fresh = tokens["input_tokens"] - tokens["cached_input_tokens"]
                    if not data["response_id"] or fresh < 0:
                        raise ValueError("Invalid usage record")
                    counts.update(calls=1, fresh=fresh, cached=tokens["cached_input_tokens"],
                                  output=tokens["output_tokens"])
                    seen.add(data["response_id"])
                    models.add(data.get("model") or "unknown")
                except (KeyError, TypeError, ValueError):
                    counts["incomplete"] += 1
    return counts, models


def main():
    """Report one recorded team or verify one worker without printing messages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("thread", nargs="?", help="Unique thread ID or prefix")
    parser.add_argument("--list", action="store_true", help="List roots in this checkout")
    parser.add_argument("--expect", help="Check one thread against an exact model ID")
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex"))
    args = parser.parse_args()
    headers, files, children = index(args.home)
    if args.list:
        if args.thread or args.expect:
            parser.error("--list takes no thread or model")
        for key, (name, cwd) in sorted(headers.items(), reverse=True):
            if name == "root" and cwd and Path(cwd) == Path.cwd():
                print(key, len(children[key]), "direct children")
        return 0
    matches = [key for key in headers if args.thread and key.startswith(args.thread)]
    if len(matches) != 1:
        parser.error("Supply a unique local thread ID or use --list from the checkout root.")
    pending = matches.copy()
    visited = set()
    seen = set()
    total = Counter()
    incomplete = False
    print("Thread  Agent  Observed model  Calls  Fresh-input  Cached-input  Output")
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        counts, models = usage(key, files[key], seen)
        total.update(counts)
        name = headers[key][0]
        print(key, name, ",".join(sorted(models)) or "unverified",
              counts["calls"], counts["fresh"], counts["cached"], counts["output"])
        incomplete |= bool(counts["incomplete"] or not models or "unknown" in models)
        if args.expect:
            return 0 if models == {args.expect} and not incomplete else 1
        pending.extend(sorted(children[key], reverse=True))
    print("TOTAL", len(visited), "threads", total["calls"], total["fresh"],
          total["cached"], total["output"])
    if incomplete:
        print("Incomplete log coverage. Missing records cannot establish a model or cost.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
