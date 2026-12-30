# Refactor work by epic

[Start here](README.md) · [Tracker](issues/R00.md) · [Dependency data](dependencies.yaml)

Ready means no declared prerequisites. E11 and E12 were added after the initial publication. Check the [live queue](https://github.com/orgs/DIAGNijmegen/projects/79/views/3) and [issue index](publication.md). Follow the [runbook](orchestration.md) before assigning work.

## E01 · Establish the CPU reference and audit existing coverage

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T01](issues/T01.md) | Map current tests to behavioral guarantees | Ready |
| [T02](issues/T02.md) | Build an independent CPU equivalence helper | Ready |
| [T03](issues/T03.md) | Separate default CPU checks from GPU selection | T01 |

## E02 · Separate shared data and live tile planning

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T04](issues/T04.md) | Unify public output structure helpers | T02 |
| [T05](issues/T05.md) | Separate live tile planning from measurement | T04 |
| [T06](issues/T06.md) | Separate model geometry from image state | T04 |

## E03 · Define extension contracts and built-in registration

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T07](issues/T07.md) | Implement a small explicit operator registry | Ready |
| [T08](issues/T08.md) | Define geometry contexts and results | T06 |
| [T09](issues/T09.md) | Assemble grouped defaults and external registration | T10, T12, T13, T14, T15, T16, T24 |

## E04 · Migrate operator mathematics and FX analysis

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T10](issues/T10.md) | Share pointwise geometry with named validators | T08 |
| [T11](issues/T11.md) | Extract shared window calculations | T08 |
| [T12](issues/T12.md) | Implement convolution geometry | T11 |
| [T13](issues/T13.md) | Implement pooling geometry | T11 |
| [T14](issues/T14.md) | Implement interpolation geometry | T08 |
| [T15](issues/T15.md) | Implement neighborhood attention geometry | T08 |
| [T16](issues/T16.md) | Bind merge and layout operations | T08 |
| [T17](issues/T17.md) | Trace models and resolve call sites once | T07, T08 |
| [T18](issues/T18.md) | Propagate geometry forward and evaluate image sizes | T09, T17 |
| [T19](issues/T19.md) | Propagate backward dependencies and finalize plans | T18 |

## E05 · Replace measured preparation with validated analytical caches

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T20](issues/T20.md) | Encode and validate analytical plans | T19 |
| [T21](issues/T21.md) | Keep cache file storage atomic and schema independent | T20 |
| [T22](issues/T22.md) | Build probe-free analytical preparation | T03, T21, T29, T30, T36 |
| [T23](issues/T23.md) | Activate analytical preparation for public and distributed callers | T22 |

## E06 · Move specialized installation and restoration into layers

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T24](issues/T24.md) | Define the specialized layer contract | T06, T07 |
| [T25](issues/T25.md) | Migrate convolution installation and restoration | T24, T12 |
| [T26](issues/T26.md) | Migrate upsampling installation and restoration | T24, T14 |
| [T27](issues/T27.md) | Migrate normalization and scaling installation | T24, T10 |
| [T28](issues/T28.md) | Migrate attention installation and restoration | T24, T15 |
| [T29](issues/T29.md) | Integrate transactional installation and reducer bindings | T09, T17, T25, T26, T27, T28 |

## E07 · Simplify the execution engine and replay

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T30](issues/T30.md) | Implement six optional callbacks and stable tile contexts | T05, T24 |
| [T31](issues/T31.md) | Consolidate output assembly and mask handling | T05 |
| [T32](issues/T32.md) | Move forward orchestration to explicit functions | T23, T31 |
| [T33](issues/T33.md) | Refactor replay and gradient ownership | T32 |
| [T34](issues/T34.md) | Preserve input saliency through replay | T33 |
| [T35](issues/T35.md) | Remove mixin inheritance and implicit engine imports | T34 |

## E08 · Rebuild behavioral coverage and hardware selection

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T36](issues/T36.md) | Rebuild mathematical and external extension tests | T01, T20 |
| [T37](issues/T37.md) | Rebuild public preparation and compatibility coverage | T35 |
| [T38](issues/T38.md) | Rebuild engine and model equivalence coverage | T35 |
| [T39](issues/T39.md) | Rebuild reducer and mask coverage | T33 |
| [T40](issues/T40.md) | Verify specialized layers on CPU and document optional GPU suites | T35 |
| [T41](issues/T41.md) | Reconcile the test inventory and run guide | T40, T47 |

## E09 · Deliver the complete MkDocs site

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T42](issues/T42.md) | Explain streaming mathematics and the CNN walkthrough | T33 |
| [T43](issues/T43.md) | Document preparation, cache and extension APIs | T33 |
| [T44](issues/T44.md) | Document engine architecture and public API | T35 |
| [T45](issues/T45.md) | Refresh installation and model tutorials | T35 |
| [T46](issues/T46.md) | Integrate the full MkDocs site and testing guide | T41, T42, T43, T44, T45 |

## E10 · Retire legacy paths and verify integration

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [T47](issues/T47.md) | Delete measured geometry and obsolete conversion dispatch | T37, T38, T39 |
| [T48](issues/T48.md) | Verify the integrated branch and prepare release evidence | T46, T40, C09 |
| [T49](issues/T49.md) | Review integration evidence and approve completion | T48, F08 |

## E11 · Consolidate analytical streaming and restore the example workflows

| ID | Deliverable | Direct prerequisites |
|---|---|---|
| [C01](issues/C01.md) | Correct grouped reducer steps and native merge geometry | Ready |
| [C02](issues/C02.md) | Make registration authoritative for geometry and cache identity | Ready |
| [C03](issues/C03.md) | Keep BatchNorm statistics and affine parameters frozen throughout streaming | Ready |
| [C04](issues/C04.md) | Remove unused LayerNorm and LayerScale state while protecting native gradients | Ready |
| [C05](issues/C05.md) | Expose the exact minimum square tile through the production analysis API | C01, C02 |
| [C06](issues/C06.md) | Retire StreamingMerge and the proof-of-concept analytical evaluator | C05 |
| [C07](issues/C07.md) | Reuse validated analytical preparation results and simplify engine ownership | C03, C04, C06 |
| [C08](issues/C08.md) | Restore all shipped comparison examples and public factories | C07 |
| [C09](issues/C09.md) | Remove historical imports and finish test and documentation migration | C08 |

## E12 · Finish registry migration, remove legacy helpers and reconcile release evidence

| Task | Deliverable | Direct prerequisites |
|---|---|---|
| [F01](issues/F01.md) | Retire keep-module overrides and preserve registered cache identity | Ready |
| [F02](issues/F02.md) | Cover public factory preparation and restore affected example paths | F01 |
| [F03](issues/F03.md) | Consolidate specialized layer conversion on the reference interface | Ready |
| [F04](issues/F04.md) | Migrate saliency checks and remove the legacy direct hook | Ready |
| [F05](issues/F05.md) | Avoid eager tile diagnostics and redundant trusted binding | Ready |
| [F06](issues/F06.md) | Distinguish diagnostic comparisons from numerical passes | F02 |
| [F07](issues/F07.md) | Simplify touched engine and layer code and finish migration guidance | F03, F04, F05 |
| [F08](issues/F08.md) | Reconcile post-T48 evidence and prepare Stephan’s final decision | F06, F07 |

## Earliest possible waves

Each wave assumes all earlier work has landed. Dispatch as soon as direct prerequisites clear. Shared paths and available runners may limit concurrency.

- **1** [T01](issues/T01.md), [T02](issues/T02.md), [T07](issues/T07.md), [C01](issues/C01.md), [C02](issues/C02.md), [C03](issues/C03.md), [C04](issues/C04.md), [F01](issues/F01.md), [F03](issues/F03.md), [F04](issues/F04.md), [F05](issues/F05.md)
- **2** [T03](issues/T03.md), [T04](issues/T04.md), [C05](issues/C05.md), [F02](issues/F02.md), [F07](issues/F07.md)
- **3** [T05](issues/T05.md), [T06](issues/T06.md), [C06](issues/C06.md), [F06](issues/F06.md)
- **4** [T08](issues/T08.md), [T24](issues/T24.md), [T31](issues/T31.md), [C07](issues/C07.md), [F08](issues/F08.md)
- **5** [T10](issues/T10.md), [T11](issues/T11.md), [T14](issues/T14.md), [T15](issues/T15.md), [T16](issues/T16.md), [T17](issues/T17.md), [T30](issues/T30.md), [C08](issues/C08.md)
- **6** [T12](issues/T12.md), [T13](issues/T13.md), [T26](issues/T26.md), [T27](issues/T27.md), [T28](issues/T28.md), [C09](issues/C09.md)
- **7** [T09](issues/T09.md), [T25](issues/T25.md)
- **8** [T18](issues/T18.md), [T29](issues/T29.md)
- **9** [T19](issues/T19.md)
- **10** [T20](issues/T20.md)
- **11** [T21](issues/T21.md), [T36](issues/T36.md)
- **12** [T22](issues/T22.md)
- **13** [T23](issues/T23.md)
- **14** [T32](issues/T32.md)
- **15** [T33](issues/T33.md)
- **16** [T34](issues/T34.md), [T39](issues/T39.md), [T42](issues/T42.md), [T43](issues/T43.md)
- **17** [T35](issues/T35.md)
- **18** [T37](issues/T37.md), [T38](issues/T38.md), [T40](issues/T40.md), [T44](issues/T44.md), [T45](issues/T45.md)
- **19** [T47](issues/T47.md)
- **20** [T41](issues/T41.md)
- **21** [T46](issues/T46.md)
- **22** [T48](issues/T48.md)
- **23** [T49](issues/T49.md)
