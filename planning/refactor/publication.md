# Proposed GitHub configuration

**Review only.** No remote action is part of this package. The following checklist is for a later authorized publisher. The proposed repository is DIAGNijmegen/lightstream and the integration branch is refactor.

## Board and classification

Use one milestone and one project named **Lightstream Core Refactor**. Keep R00 as the parent of E01–E10. Each T issue has one epic parent. Use native “blocked by” relationships between tasks. The task graph is acyclic even though work in some epics interleaves. Never infer blockers between whole epics. Having the same parent does not force a sequence.

- Use [labels.yaml](labels.yaml) for names, descriptions and six-digit colors. Each leaf has a type, area, priority and risk. Only add a needs label for a real constraint. GPU verification belongs to Stephan and stays outside the issue graph. Check for existing required GPU statuses before launching work and report conflicts to the owner. P0 unlocks foundational work or protects integration. P1 is required work. P2 is reserved for later improvements.
- Project statuses are Backlog, Ready, In progress, Review, Verification and Done. Keep blocked work in Backlog or its current review state with a native dependency. Do not duplicate blockers with a status label.
- Save views for unassigned ready tasks, blocked tasks, active claims, human review and epic progress. Show owner, parent, priority and open PR. Change readiness after reviewing current dependencies.
- Decide whether to adopt the repository-wide PR template. Task and epic forms are for follow-up work. The initial import uses the richer prepared cards.

## Safe import order after approval

1. Confirm destination, write authorization, project access and reviewed branch SHA. Validate the local package. Compare proposed titles against existing issues and check label collisions. Reuse matching objects after checking their purpose. Avoid overwriting unrelated labels.
2. Maintain a durable import ledger keyed by repository and stable local ID. Record real issue number, node ID, URL and completed operations. On interruption search for the stable ID and verify the result before retrying a create.
3. Establish labels, milestone and project. Create R00, then epics, then tasks. Preserve local IDs in titles. Attach milestone, labels and project. Start in Backlog. Never interpret local IDs as real issue numbers.
4. After IDs exist, resolve local card links to native issue URLs and repository links to the reviewed revision. Set native parent relationships and then each direct blocked-by edge from the manifest. Reconcile title and body without losing live edits. Generated dependency summaries may be removed from posted bodies once native relationships are verified.
5. Read back 60 issues, 59 parent links, every dependency and label. Check T22 and T49 manually and compare the three initial candidates with the backlog. Resolve partial failures before enabling dispatch. Leave assignment and starting work for explicit authorization.

If a tool cannot create native relationships, report the missing operation and retain the mapping for a capable client. A written checklist alone cannot reproduce the blocked indicators.
