"""Check the local handoff with Python 3.10+ and PyYAML. No remote access."""

import re
from graphlib import TopologicalSorter
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return path.read_text(encoding="utf-8")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate():
    manifest = yaml.safe_load(read(HERE / "dependencies.yaml"))
    labels = yaml.safe_load(read(HERE / "labels.yaml"))
    issues = manifest["issues"]
    tasks = {key: row for key, row in issues.items() if key.startswith(("T", "C", "F"))}
    root = manifest["root"]
    epics = {f"E{i:02}" for i in range(1, 13)}
    task_ids = {f"T{i:02}" for i in range(1, 50)} | {f"C{i:02}" for i in range(1, 10)}
    task_ids.update(f"F{i:02}" for i in range(1, 9))
    require(root == "R00" and set(issues) == epics | {root} | task_ids,
            "Unexpected tracker, epic or task IDs")
    require(set((HERE / "issues").glob("*.md")) ==
            {HERE / row["file"] for row in issues.values()}, "Missing or extra card")
    for label, info in labels.items():
        require(re.fullmatch("[0-9A-Fa-f]{6}", info["color"]) and info["description"], label)

    backlog = read(HERE / "backlog.md")
    tracker = read(HERE / issues[root]["file"])
    graph = {}
    ready = []
    for key, row in issues.items():
        parent = row["parent"]
        deps = row["blocked_by"]
        card = read(HERE / row["file"])
        require(row["file"] == f"issues/{key}.md", key)
        require(card.startswith(f"# {key} · {row['title']}\n"), f"Title {key}")
        require(set(row["labels"]) <= labels.keys(), f"Labels {key}")
        require(all(f"`{label}`" in card for label in row["labels"]), f"Card labels {key}")
        if key == root:
            require(parent is None, "Tracker has a parent")
        else:
            require(parent in issues, f"Unknown parent of {key}")
            require(f"({key}.md)" in read(HERE / issues[parent]["file"]), f"Child {key}")
            require(f"({parent}.md)" in card, f"Parent {key}")
        if key not in tasks:
            require(not deps and (key == root or parent == root), key)
            children = [k for k, item in issues.items() if item["parent"] == key]
            listed = re.findall(r"^[-|] (?:\[ \] )?\[([TECF]\d{2})", card, re.M)
            require(children and sorted(listed) == sorted(children), f"Children of {key}")
            if key in epics:
                require(f"[{key} · {row['title']}]({key}.md)" in tracker, f"Tracker {key}")
                require(f"## {key} · {row['title']}" in backlog, f"Epic title {key}")
            continue
        require(parent.startswith("E") and issues[parent]["parent"] == root, key)
        require(len(set(deps)) == len(deps) and set(deps) <= tasks.keys(), key)
        require(re.findall(r"`([^`]+)`", card.split("**Labels** ")[1].splitlines()[0])
                == row["labels"], f"Unexpected or missing label on {key}")
        graph[key] = deps
        if not deps:
            ready.append(key)
        for field, expected in [
            ("Blocked by", deps),
            ("Directly unblocks", [k for k, v in tasks.items() if key in v["blocked_by"]]),
        ]:
            line = next(s for s in card.splitlines() if s.startswith(f"**{field}**"))
            require(re.findall(r"\[([TCF]\d+)\]", line) == expected, f"{key} {field}")
        dep_text = ", ".join(deps) or "Ready"
        for page, prefix in [(backlog, "issues/"), (read(HERE / issues[parent]["file"]), "")]:
            entry = f"| [{key}]({prefix}{key}.md) | {row['title']} | {dep_text} |"
            require(page.count(entry) == 1, f"Index {key}")

    require("needs:gpu" not in labels, "GPU checks belong to the owner checklist")
    depths, ancestors = {}, {}
    for key in TopologicalSorter(graph).static_order():
        deps = graph[key]
        indirect = set().union(*(ancestors[d] for d in deps))
        # T40 still needs explicit sign-off despite earlier downstream integration.
        expected = {"T40"} if key == "T48" else set()
        require(indirect.intersection(deps) == expected, f"Unexpected redundant edges on {key}")
        ancestors[key] = indirect.union(deps)
        depths[key] = 1 + max((depths[d] for d in deps), default=0)

    require(ancestors["T49"] == set(tasks) - {"T49"}, "Disconnected work")
    require("T40" not in ancestors["T47"], "Keep cleanup independent of T40")
    require(set(graph["T48"]) == {"T46", "T40", "C09"}, "T48 release prerequisites")
    for key in issues:
        if key.startswith("C"):
            require(issues[key]["parent"] == "E11" and "needs:agent-review" in issues[key]["labels"],
                    f"E11 review policy for {key}")
    require(set(graph["T49"]) == {"T48", "F08"}, "T49 evidence")
    for key in (k for k in tasks if k.startswith("F")):
        independent = key in {"F01", "F03", "F04", "F05", "F08"}
        require(tasks[key]["parent"] == "E12" and
                ("needs:agent-review" in tasks[key]["labels"]) == independent,
                f"E12 review policy for {key}")
    checkpoints = {
        "F08": {f"F{i:02}" for i in range(1, 8)},
        "T04": {"T02"},
        "T22": {"T03", "T21", "T29", "T30", "T36"},
        "T32": {"T23", "T31"},
        "T41": {"T40", "T47"},
        "T42": {"T33"},
        "T48": {"T41", "T46", "T47", "C09"},
    }
    for key, prerequisites in checkpoints.items():
        require(prerequisites <= ancestors[key], f"Missing prerequisite for {key}")
    waves = re.findall(r"^- \*\*(\d+)\*\* (.+)$", backlog, re.M)
    require(len(waves) == max(depths.values()), "Missing or extra waves")
    for number, (label, line) in enumerate(waves, 1):
        expected = sorted(k for k, depth in depths.items() if depth == number)
        listed = re.findall(r"\[([TCF]\d+)\]\(issues/\1\.md\)", line)
        require(int(label) == number and sorted(listed) == expected, f"Wave {number}")
    starts = re.findall(r"^\| \[([TCF]\d+)\]", read(HERE / "README.md"), re.M)
    require(sorted(starts) == sorted(ready), "Initial candidates disagree")

    pages = list(HERE.rglob("*.md")) + [ROOT / "AGENTS.md"]
    for path in (ROOT / ".agents/skills").glob("*/SKILL.md"):
        front = yaml.safe_load(read(path).split("---", 2)[1])
        require(front["name"] == path.parent.name and front["description"], str(path))
        pages.append(path)
    for path in pages:
        for target in re.findall(r"\]\(([^)]+)\)", read(path)):
            if "://" not in target and not target.startswith("#"):
                require((path.parent / target.split("#")[0]).exists(), f"{path} -> {target}")
    for path in (ROOT / ".github/ISSUE_TEMPLATE").glob("refactor-*.yml"):
        form = yaml.safe_load(read(path))
        require(form["body"] and set(form["labels"]) <= labels.keys(), str(path))
    print(f"{len(issues)} cards, {len(issues)-1} parent links, "
          f"{sum(map(len, graph.values()))} dependency edges, {len(labels)} labels")
    print("Initial candidates:", ", ".join(ready))


if __name__ == "__main__":
    validate()
