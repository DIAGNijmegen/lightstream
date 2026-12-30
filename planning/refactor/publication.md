# Published GitHub handoff

[Tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373) · [Milestone 1](https://github.com/DIAGNijmegen/lightstream/milestone/1) · [Project 79](https://github.com/orgs/DIAGNijmegen/projects/79)

The initial publication from [461c308](https://github.com/DIAGNijmegen/lightstream/commit/461c30828acbd1d1f5cc4dff6492cbca14c4281b) included one tracker, ten epics, 49 tasks, 59 parent links, 78 native dependencies and [23 labels](labels.yaml). Use the existing objects. GitHub holds live state. The [runbook](orchestration.md) covers reconciliation.

With [E12](issues/E12.md) the index covers 12 epics, 66 tasks, 79 cards including the tracker, 78 parent links and 96 direct dependencies.

## Views and status

The added [agent review queue](https://github.com/DIAGNijmegen/lightstream/issues?q=is%3Aopen+label%3Aneeds%3Aagent-review) includes F01, F03–F05, F08, C01–C09 and the original review tasks. The open Human review view is reserved for T49. T08 retains its historical label.

[Workflow](https://github.com/orgs/DIAGNijmegen/projects/79/views/2) · [Ready](https://github.com/orgs/DIAGNijmegen/projects/79/views/3) · [Blocked backlog](https://github.com/orgs/DIAGNijmegen/projects/79/views/4) · [Active claims](https://github.com/orgs/DIAGNijmegen/projects/79/views/5) · [Human review](https://github.com/orgs/DIAGNijmegen/projects/79/views/6) · [Epic progress](https://github.com/orgs/DIAGNijmegen/projects/79/views/7)

| Status | When Sol sets it on a task |
|---|---|
| Backlog | Prerequisites or decisions are outstanding. Maintain native blockers separately. |
| Ready | All direct prerequisites have been reviewed and integrated. The task is available. |
| In progress | A worker has a recorded claim. |
| Review | A PR is ready for review. Record independent review and Sol approval where required. |
| Verification | Confirm the reviewed diff landed. Record unrun checks without waiting for owner results. |
| Done | Record the integration evidence and close the completed issue. T49 requires Stephan’s decision. |

## Issue index

Use the stable ID for the local card and the linked number for GitHub. Issue numbers reflect creation order. Check direct dependencies before scheduling.

| Local card | GitHub | Outcome |
|---|---|---|
| [E01](issues/E01.md) | [#374](https://github.com/DIAGNijmegen/lightstream/issues/374) | Establish the CPU reference and audit existing coverage |
| [E02](issues/E02.md) | [#375](https://github.com/DIAGNijmegen/lightstream/issues/375) | Separate shared data and live tile planning |
| [E03](issues/E03.md) | [#376](https://github.com/DIAGNijmegen/lightstream/issues/376) | Define extension contracts and built-in registration |
| [E04](issues/E04.md) | [#377](https://github.com/DIAGNijmegen/lightstream/issues/377) | Migrate operator mathematics and FX analysis |
| [E05](issues/E05.md) | [#378](https://github.com/DIAGNijmegen/lightstream/issues/378) | Replace measured preparation with validated analytical caches |
| [E06](issues/E06.md) | [#379](https://github.com/DIAGNijmegen/lightstream/issues/379) | Move specialized installation and restoration into layers |
| [E07](issues/E07.md) | [#380](https://github.com/DIAGNijmegen/lightstream/issues/380) | Simplify the execution engine and replay |
| [E08](issues/E08.md) | [#381](https://github.com/DIAGNijmegen/lightstream/issues/381) | Rebuild behavioral coverage and hardware selection |
| [E09](issues/E09.md) | [#382](https://github.com/DIAGNijmegen/lightstream/issues/382) | Deliver the complete MkDocs site |
| [E10](issues/E10.md) | [#383](https://github.com/DIAGNijmegen/lightstream/issues/383) | Retire legacy paths and verify integration |
| [R00](issues/R00.md) | [#373](https://github.com/DIAGNijmegen/lightstream/issues/373) | Lightstream Core Refactor |
| [T01](issues/T01.md) | [#384](https://github.com/DIAGNijmegen/lightstream/issues/384) | Map current tests to behavioral guarantees |
| [T02](issues/T02.md) | [#385](https://github.com/DIAGNijmegen/lightstream/issues/385) | Build an independent CPU equivalence helper |
| [T03](issues/T03.md) | [#387](https://github.com/DIAGNijmegen/lightstream/issues/387) | Separate default CPU checks from GPU selection |
| [T04](issues/T04.md) | [#388](https://github.com/DIAGNijmegen/lightstream/issues/388) | Unify public output structure helpers |
| [T05](issues/T05.md) | [#389](https://github.com/DIAGNijmegen/lightstream/issues/389) | Separate live tile planning from measurement |
| [T06](issues/T06.md) | [#390](https://github.com/DIAGNijmegen/lightstream/issues/390) | Separate model geometry from image state |
| [T07](issues/T07.md) | [#386](https://github.com/DIAGNijmegen/lightstream/issues/386) | Implement a small explicit operator registry |
| [T08](issues/T08.md) | [#391](https://github.com/DIAGNijmegen/lightstream/issues/391) | Define geometry contexts and results |
| [T09](issues/T09.md) | [#406](https://github.com/DIAGNijmegen/lightstream/issues/406) | Assemble grouped defaults and external registration |
| [T10](issues/T10.md) | [#394](https://github.com/DIAGNijmegen/lightstream/issues/394) | Share pointwise geometry with named validators |
| [T11](issues/T11.md) | [#395](https://github.com/DIAGNijmegen/lightstream/issues/395) | Extract shared window calculations |
| [T12](issues/T12.md) | [#401](https://github.com/DIAGNijmegen/lightstream/issues/401) | Implement convolution geometry |
| [T13](issues/T13.md) | [#402](https://github.com/DIAGNijmegen/lightstream/issues/402) | Implement pooling geometry |
| [T14](issues/T14.md) | [#396](https://github.com/DIAGNijmegen/lightstream/issues/396) | Implement interpolation geometry |
| [T15](issues/T15.md) | [#397](https://github.com/DIAGNijmegen/lightstream/issues/397) | Implement neighborhood attention geometry |
| [T16](issues/T16.md) | [#398](https://github.com/DIAGNijmegen/lightstream/issues/398) | Bind merge and layout operations |
| [T17](issues/T17.md) | [#399](https://github.com/DIAGNijmegen/lightstream/issues/399) | Trace models and resolve call sites once |
| [T18](issues/T18.md) | [#408](https://github.com/DIAGNijmegen/lightstream/issues/408) | Propagate geometry forward and evaluate image sizes |
| [T19](issues/T19.md) | [#410](https://github.com/DIAGNijmegen/lightstream/issues/410) | Propagate backward dependencies and finalize plans |
| [T20](issues/T20.md) | [#411](https://github.com/DIAGNijmegen/lightstream/issues/411) | Encode and validate analytical plans |
| [T21](issues/T21.md) | [#412](https://github.com/DIAGNijmegen/lightstream/issues/412) | Keep cache file storage atomic and schema independent |
| [T22](issues/T22.md) | [#414](https://github.com/DIAGNijmegen/lightstream/issues/414) | Build probe-free analytical preparation |
| [T23](issues/T23.md) | [#415](https://github.com/DIAGNijmegen/lightstream/issues/415) | Activate analytical preparation for public and distributed callers |
| [T24](issues/T24.md) | [#392](https://github.com/DIAGNijmegen/lightstream/issues/392) | Define the specialized layer contract |
| [T25](issues/T25.md) | [#407](https://github.com/DIAGNijmegen/lightstream/issues/407) | Migrate convolution installation and restoration |
| [T26](issues/T26.md) | [#403](https://github.com/DIAGNijmegen/lightstream/issues/403) | Migrate upsampling installation and restoration |
| [T27](issues/T27.md) | [#404](https://github.com/DIAGNijmegen/lightstream/issues/404) | Migrate normalization and scaling installation |
| [T28](issues/T28.md) | [#405](https://github.com/DIAGNijmegen/lightstream/issues/405) | Migrate attention installation and restoration |
| [T29](issues/T29.md) | [#409](https://github.com/DIAGNijmegen/lightstream/issues/409) | Integrate transactional installation and reducer bindings |
| [T30](issues/T30.md) | [#400](https://github.com/DIAGNijmegen/lightstream/issues/400) | Implement six optional callbacks and stable tile contexts |
| [T31](issues/T31.md) | [#393](https://github.com/DIAGNijmegen/lightstream/issues/393) | Consolidate output assembly and mask handling |
| [T32](issues/T32.md) | [#416](https://github.com/DIAGNijmegen/lightstream/issues/416) | Move forward orchestration to explicit functions |
| [T33](issues/T33.md) | [#417](https://github.com/DIAGNijmegen/lightstream/issues/417) | Refactor replay and gradient ownership |
| [T34](issues/T34.md) | [#418](https://github.com/DIAGNijmegen/lightstream/issues/418) | Preserve input saliency through replay |
| [T35](issues/T35.md) | [#422](https://github.com/DIAGNijmegen/lightstream/issues/422) | Remove mixin inheritance and implicit engine imports |
| [T36](issues/T36.md) | [#413](https://github.com/DIAGNijmegen/lightstream/issues/413) | Rebuild mathematical and external extension tests |
| [T37](issues/T37.md) | [#423](https://github.com/DIAGNijmegen/lightstream/issues/423) | Rebuild public preparation and compatibility coverage |
| [T38](issues/T38.md) | [#424](https://github.com/DIAGNijmegen/lightstream/issues/424) | Rebuild engine and model equivalence coverage |
| [T39](issues/T39.md) | [#419](https://github.com/DIAGNijmegen/lightstream/issues/419) | Rebuild reducer and mask coverage |
| [T40](issues/T40.md) | [#425](https://github.com/DIAGNijmegen/lightstream/issues/425) | Verify specialized layers on CPU and document optional GPU suites |
| [T41](issues/T41.md) | [#429](https://github.com/DIAGNijmegen/lightstream/issues/429) | Reconcile the test inventory and run guide |
| [T42](issues/T42.md) | [#420](https://github.com/DIAGNijmegen/lightstream/issues/420) | Explain streaming mathematics and the CNN walkthrough |
| [T43](issues/T43.md) | [#421](https://github.com/DIAGNijmegen/lightstream/issues/421) | Document preparation, cache and extension APIs |
| [T44](issues/T44.md) | [#426](https://github.com/DIAGNijmegen/lightstream/issues/426) | Document engine architecture and public API |
| [T45](issues/T45.md) | [#427](https://github.com/DIAGNijmegen/lightstream/issues/427) | Refresh installation and model tutorials |
| [T46](issues/T46.md) | [#430](https://github.com/DIAGNijmegen/lightstream/issues/430) | Integrate the full MkDocs site and testing guide |
| [T47](issues/T47.md) | [#428](https://github.com/DIAGNijmegen/lightstream/issues/428) | Delete measured geometry and obsolete conversion dispatch |
| [T48](issues/T48.md) | [#431](https://github.com/DIAGNijmegen/lightstream/issues/431) | Verify the integrated branch and prepare release evidence |
| [T49](issues/T49.md) | [#432](https://github.com/DIAGNijmegen/lightstream/issues/432) | Review integration evidence and approve completion |
| [E11](issues/E11.md) | [#525](https://github.com/DIAGNijmegen/lightstream/issues/525) | Consolidate analytical streaming and restore the example workflows |
| [C01](issues/C01.md) | [#526](https://github.com/DIAGNijmegen/lightstream/issues/526) | Correct grouped reducer steps and native merge geometry |
| [C02](issues/C02.md) | [#527](https://github.com/DIAGNijmegen/lightstream/issues/527) | Make registration authoritative for geometry and cache identity |
| [C03](issues/C03.md) | [#528](https://github.com/DIAGNijmegen/lightstream/issues/528) | Keep BatchNorm statistics and affine parameters frozen throughout streaming |
| [C04](issues/C04.md) | [#529](https://github.com/DIAGNijmegen/lightstream/issues/529) | Remove unused LayerNorm and LayerScale state while protecting native gradients |
| [C05](issues/C05.md) | [#530](https://github.com/DIAGNijmegen/lightstream/issues/530) | Expose the exact minimum square tile through the production analysis API |
| [C06](issues/C06.md) | [#531](https://github.com/DIAGNijmegen/lightstream/issues/531) | Retire StreamingMerge and the proof-of-concept analytical evaluator |
| [C07](issues/C07.md) | [#532](https://github.com/DIAGNijmegen/lightstream/issues/532) | Reuse validated analytical preparation results and simplify engine ownership |
| [C08](issues/C08.md) | [#533](https://github.com/DIAGNijmegen/lightstream/issues/533) | Restore all shipped comparison examples and public factories |
| [C09](issues/C09.md) | [#534](https://github.com/DIAGNijmegen/lightstream/issues/534) | Remove historical imports and finish test and documentation migration |
| [E12](issues/E12.md) | [#545](https://github.com/DIAGNijmegen/lightstream/issues/545) | Finish registry migration, remove legacy helpers and reconcile release evidence |
| [F01](issues/F01.md) | [#546](https://github.com/DIAGNijmegen/lightstream/issues/546) | Retire keep-module overrides and preserve registered cache identity |
| [F02](issues/F02.md) | [#547](https://github.com/DIAGNijmegen/lightstream/issues/547) | Cover public factory preparation and restore affected example paths |
| [F03](issues/F03.md) | [#548](https://github.com/DIAGNijmegen/lightstream/issues/548) | Consolidate specialized layer conversion on the reference interface |
| [F04](issues/F04.md) | [#549](https://github.com/DIAGNijmegen/lightstream/issues/549) | Migrate saliency checks and remove the legacy direct hook |
| [F05](issues/F05.md) | [#550](https://github.com/DIAGNijmegen/lightstream/issues/550) | Avoid eager tile diagnostics and redundant trusted binding |
| [F06](issues/F06.md) | [#551](https://github.com/DIAGNijmegen/lightstream/issues/551) | Distinguish diagnostic comparisons from numerical passes |
| [F07](issues/F07.md) | [#552](https://github.com/DIAGNijmegen/lightstream/issues/552) | Simplify touched engine and layer code and finish migration guidance |
| [F08](issues/F08.md) | [#553](https://github.com/DIAGNijmegen/lightstream/issues/553) | Reconcile post-T48 evidence and prepare Stephan’s final decision |
