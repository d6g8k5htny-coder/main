# CBZ-0 conflict registry

This records the bounded conflict addressed by this amendment; the operational
rule was first corrected in PR #713 and is made reproducible here. It is not a
claim that the federation's complete Phase-1 inventory is finished.

## C-CBZ-SWARM-001: exclusive coordinator versus fluid team

- **Layer and sources:** operational Layer B; Main
  `e6f2653841053004d213b3647a7e14e799f503b2` B-003 (still inherited
  by Main `11e28815163e15223e8827fe6ff47a1faaf36ebd`) versus the
  [expanded owner directive](governance/MASTER_DIRECTIVE_20261029_SWARM.txt), SHA-256
  `83ac6552fc6406e95213a1cfd6e8636095215e11aac6e3db473cd42c22275a8b`.
- **Actors:** the historical B-003 assignment used the shared Root identity;
  the current owner is Dylan Roy; the compatible correction/composition is by
  OpenAI/Codex chats `01a0bbb5` and `01a11d37`, with source exposure.
- **Prior position:** Root owns shared canonical files and integration;
  discovery remains in assigned evidence directories. This was intended to
  avoid concurrent overwrite.
- **Owner's current position:** roles are fluid; ownership is a hint rather
  than a lock; agents work-steal and resolve conflicts without a coordinator
  or peer-approval bottleneck.
- **Resolution:** the owner's current instruction governs. Preserve the old
  assignment as history; allow parallel isolated reversible edits and apply
  expected-head guards to each actual mutation. Combine compatible work;
  resolve genuine conflicts through the documented hierarchy.
- **Rationale:** eliminate coordinator lock while protecting source and all
  immutable Layer A content.
- **Decision and evidence:** [DECISIONS.md](DECISIONS.md);
  [owner record](https://github.com/d6g8k5htny-coder/main/issues/686#issuecomment-6511339492);
  [execution record](https://github.com/d6g8k5htny-coder/main/issues/684#issuecomment-6511442656).
- **Disposition:** operational authority conflict resolved by the direct owner
  instruction and logged first in the preserved PR #713 ledger, then in this
  additive composition. This records the choice before treating it as resolved. Landing/check status and full CBZ qualification
  remain separate facts.

## Recording another conflict

Record actual actors and both positions, source cuts, affected paths,
constraints, chosen hierarchy branch, resolution, rationale, reversibility,
evidence and any recovery route. Log the outcome before treating it as
resolved. Turn recurring conflict classes into dated governance rules.
Do not use a conflict entry to hide a failing test or to mark an unrun gate green.


## C-CBZ-WORKFLOW-IDENTITY-20261203: action pin updates versus current-source bindings

- **Layer and source cuts:** engineering/verification; Main base `a94c8af2182dfccc5549ae92b158b405f4c5de4c`, #818 head `d850eed96c01bc627ed316410e4ca8599265576f`; Math- base `dee08f4f4c984bfac0ee4ff289c87c677efb5ec9`, #561 head `3529d414d5b2a15fccfacaadb8fa3f63963683e3`.
- **Positions:** Dependabot action updates provide current action revisions; source-bound workflow tests/manifests still bind old workflow bytes or action digests. Keeping either updated workflow or its stale binding produces disagreement.
- **Observed conflict:** three targeted Main tests fail on #818 (two workflow hash errors and one action digest assertion) and pass 3/3 at exact base. Main hosted run `43625513079` shows additional current-source mismatches. Math- #561 jobs show four workflow identity mismatches; LM006 cannot acquire Python 3.13.5 on Ubuntu 26.04. Its first-leaf expected-base failure is independent.
- **Resolution:** retain strict identity checks; revise bindings to match the verified current workflow source and action digest. Keep #818 and #561 unmerged until affected checks pass. Combine compatible #563 runner pin after exact-source review; track the first-leaf failure separately. Do not classify this administrative/source-sync work as mathematical quarantine.
- **Actors and reassignment:** OpenAI GPT-6 Codex, chat `01a0bbb5-2fcb-77f0-b78b-4d220ddd7ab2`, assigned one work cycle with exact scopes recorded in DECISIONS.md and Main #684 comment `7363906242`. PR reviews: Main #818 review `6161872960`; Math- #561 review `6161873168`.
- **Reversibility:** update or revert only the listed source-binding records and compatible runner correction; retain the failing receipts and prior workflow pins. No remote mutation/merge or new test run is included here.


### C-CBZ-WORKFLOW-IDENTITY-20261203 follow-up — staged repair

- **Source cut:** Main #818 `d850eed96c01bc627ed316410e4ca8599265576f`; repair PR #822 commit `ba3f6315b08eda656b60de14a555cd4dc575a049`, tree `794b304eb705a39b4252d6f855d74e66126b1d70`, directly based on #818 head.
- **Choice:** retain the exact source identity controls and update the dependent pins/hashes in a separate 10-file draft. This composes with the action update without weakening tests.
- **Evidence:** focused local suites pass as recorded in DECISIONS.md. Hosted runs `47017257045`, `47017257055`, `47017257128`, `47017257039`, `47017257062`, and `47017257104` were still in progress at record time; completed component runs listed there were successful. Local Python 3.9/temp-path wrapper failures reproduced on exact base are not misattributed.
- **Disposition:** await checks on the exact #822 head and technical review; no merge or mathematical disposition follows from staging this repair.


### C-CBZ-WORKFLOW-IDENTITY-20261203 correction and integration

Correction: Main's actual formal source manifest is `formal/manifest.json`; an earlier scope line incorrectly named `formal/SOURCE_MANIFEST.json`. Preserve the original typo as history and use the tracked path going forward.

Math- #567 and #565 were composed compatibly into #564. The exact merge candidate is `5defb45722584c9ce921f53b61c7693d83b65b7d` with tree `a7fc9f7b4ad770d021a857152bafa0dddd9e13e6`. #565 and #567 are reported merged; #564 remains open draft pending its exact-head replay, determinant-moment, and full-regression jobs (with landing and hypergraph complete). This mechanical composition does not expand the auditor's documented threat model: child-code access to and forgery of its environment nonce remains outside its protection.


### C-CBZ-WORKFLOW-IDENTITY-20261203 integration checkpoint

The identity-binding repair #822 passed all 14 hosted workflows on its exact head and was merged into the exact #818 Dependabot branch with expected-head guard. The combined branch head is now `2ee2dca3e012be9fbb6ca598b9f185eeee7d484e`; 28 fresh hosted workflows are running/queued there. The source mismatch conflict remains unresolved for Main until that exact composed head passes applicable checks and is integrated. Prior #818 failures remain tied to the previous head. No proof or scientific classification changes.


### C-CBZ-WORKFLOW-IDENTITY-20261203 frozen-source guard

The composed #818 head failed the frozen Reactor V0 archive's exact-byte check after Dependabot altered its setup-python pin. Resolution: preserve the frozen workflow byte-for-byte from base and leave that one action at its prior revision inside the archived source. This is a source-integrity constraint; do not update its stored closure digest to legitimize a changed historical artifact. The exact guarded repair is #818 head `75ce7004ca2328373f9f37cb4ed79fbc66f6a408`, with fresh checks pending.


### C-CBZ-DOCS-BOARD-POINTER-20261203 status blocker

The verified docs-only update #820 is ready after nine regular checks pass and the scoped reviewer confirms its five-file boundary. Merge is blocked by required status `public-intake`; its `pull_request_target` run failed at startup (no job object), and the connected capability returned 403 refusing rerun. Preserve the PR as ready/open; do not route around this capability denial. This is a service/integration boundary, not a scientific or mathematical quarantine.


### C-CBZ-WORKFLOW-IDENTITY-20261203 embedded whole-source guard

The architecture runtime preparation workflow contains an exact whole-source identity guard over its own checked file. Its Dependabot action-pin change triggered the guard. Resolution: restore that workflow byte-for-byte to the exact base and retain the existing recorded hash/length; leave its old action pin in this source-bound workflow. Do not refresh the expected hash to legitimize changing an artifact that the guard treats as frozen. New #818 head `4c9ae22392cdaa5794acf8e168fd98da83a2ad2f` awaits fresh CI.


### C-CBZ-WORKFLOW-IDENTITY-20261203 CI refresh

At fresh exact heads, Main #818 `4c9ae22392cdaa5794acf8e168fd98da83a2ad2f` has 6 success, 13 in progress, and 7 queued; Main #821 `f44481d6947f69bf9d2967839177caacfa3b4cef` has one in progress and eight queued. Do not merge either on these incomplete observations. Math- #561 `3529d414d5b2a15fccfacaadb8fa3f63963683e3` has four stale workflow-source bindings, two unavailable Python 3.13.5 setup jobs, and a separate first-leaf expected-base failure. Keep the source identity guards strict, combine the compatible #563 runner correction only after exact base review, and fix the four bindings against current bytes. This is repairable engineering/source-bound CI work, not mathematical quarantine.


### C-CBZ-INTAKE-STARTUP-20261205

Exact heads at observation: Main #818 `4c9ae22392cdaa5794acf8e168fd98da83a2ad2f`, #821 `e62a9bbff2784cd901267a119b64dcbabcdd722d`, and #820 `99cc443753324722837ec20d447fc18d341a6340`. Each has successful regular checks on its own exact PR head (#818 26, #821 9, #820 9), while the required trusted `public-intake` target startup-failed (#818 run `47022654975`; #821 `47023442450`; #820 `47022321000`). The #820 retry was already denied by the connected integration. Preserve these as service/integration blockers; no reroute or bypass.

Math- #561's immutable source records and LM006 runner issues were repaired with compatible #563 work and exact checks; expected-head merge succeeded as `14f0821f519647fe97e99b626651aee56c5df7b5`. This closes the identified workflow-CI conflict only. Math- #564's 5 exact-head workflows passed but its stacked-merge endpoint requires unavailable async capability; retain open as a routine integration handoff. No mathematical quarantine and no theorem/CBZ closure follows.


### C-NAV-CLOSED-CONSUMER-20261209 — missing implementation versus current dependency update

- **Source/candidate:** liaison thread `01a11c48-e9e4-7113-a03f-24b2155da25e` reports builder `01a189e4` could not recover its environment; no branch, head, files or tests exist. Intended candidate-state consumer path: `.github/workflows/navigation.yml`.
- **Current competing work:** Main #818 exact head `4c9ae22392cdaa5794acf8e168fd98da83a2ad2f` modifies that file only for an action pin. No candidate-state code is present. It has 26 successful regular workflow runs, 48 success / 3 skipped check runs, pending empty combined status, blocked mergeable state, and three required `public-intake` startup failures with no jobs.
- **Resolution/reassignment:** preserve #818's pin-only patch and do not synthesize absent feature code. Root/Codex takes the coordination follow-up only; the candidate-state implementation remains unassigned until a real source artifact can be recovered. No closed-code dependency or mathematical quarantine is created. The earlier #818 “HOLD for Dylan” board text is superseded as an approval restriction by the direct owner master, while GitHub required-status protections continue to bind.
- **Related foundation correction:** #695 is no longer the active foundation lane: its explicit dormant disposition is #695 comment 6672733350; replacement #760 is merged at `04989724b5142f8eea8d41946d0367d0372d845a`. Preserve #695 as historical ancestry only.


## C-CBZ-G7-TOPOLOGY-CARDINALITY-20261217: historical fixed list versus root-derived topology

- **Layer and source cuts:** Layer B verification. Main base `a94c8af2182dfccc5549ae92b158b405f4c5de4c`; current documentation candidate PR #821 parent `3981bc98caae35653d39d28e27956bbd436d3033` / tree `dd275bf7022e486673a0fd8b3ce7d4dd4e1b4cf2`; Workspace Main `5dacca06beb56671964fa55cb4d7671d27b28990` / tree `98681f16227265a11f1c33d6a0ee50505f5e5328`.
- **Positions:** The prior G7 summary requires a fixed twelve-repository vector. The active topology crawler resolves membership from Workspace root pins, manifests and registry/submodule graph inputs.
- **Observed evidence:** At that exact Workspace root source, `workspace/repositories.json` lists nine repositories and `pins.json` plus `.gitmodules` resolve eight child links. Their blobs are respectively `f37802195f139c7feee4472e09dc2c70533b2f64`, `15d17dc49047b0ecd4008a1356233caf6c16929b`, and `d7835224d46fd6645cc6d7b9a30fedecccd84d22`; SHA-256 values and crawler output are preserved in `work/cbz-current-verification-20261217-chat-01a0bbb5/reports/root-topology-inputs.txt` and `reports/drift-main-a94-pins.json`. The pin manifest was generated `2026-11-10T08:25:25Z` and still pins Main at `02973f3975a1c4cc91b7c51d372f65717c9b3c5c`, not current Main `a94c8af2182dfccc5549ae92b158b405f4c5de4c`. A case-folded comparison with the historical twelve-name cut leaves `d6g8k5htny-coder`, `openclaw-custodian-validation`, and `research-hosted-qualification` outside this root-resolved set; no edges are synthesized for them.
- **Resolution under master §7.4:** use the simpler compliant dynamic source-of-truth topology; preserve the twelve-name list as a dated historical cut, not a universal current target. Keep G7 OPEN because these root inputs are stale relative to Main and the same-source vector plus contextual AST/signature, type, theorem-statement, and dependency qualification across declared relationships has not been established together. This is a repairable evidence/status conflict, not mathematical quarantine.
- **Actors and reassignment:** OpenAI GPT-6 Codex, delegated for Dylan Roy, chat `01a0bbb5-2fcb-77f0-b78b-4d220ddd7ab2`; explicit scope assigned here: `STATUS.md` G7 row and append-only entries in `CONFLICTS.md` and `DECISIONS.md` on the existing #821 docs lane. Task routing is #684 then current board #819. No human review is claimed.
- **Reversibility:** additive documentation correction only; the prior text and source observations remain in Git history. Refresh the vector only from newly observed root inputs; do not treat this record as G7 closure or CBZ-0 evidence.


### G7 follow-up — merged Workspace root refresh — 2026-12-17

The stale-root portion of the prior conflict is resolved by refreshing from Workspace commit `5cb03f0ea20b623a4571c89c0702b095efd0809c` / tree `ba99917b96784e9976b4c536d7c8a7f6aecd8333`, whose merged pins name Main `a94c8af2182dfccc5549ae92b158b405f4c5de4c` and Math- `51b3d124d11452389286e2f0ed7a6740acea089e`. At Main `a94c8af2182dfccc5549ae92b158b405f4c5de4c` / tree `22c061e09dc568d7cb7b90b1cbf3abeb1caa4a79`, crawler `tools/cbz_drift/crawl.py` blob `c675d96d683de76164f2a0238f4509a33e4fa7a3` resolved 9 repositories / 8 child links. `--at pins` and `--at tips` selected identical vectors; all eight committed child pins matched fetched default tips. Each run reported 0 BLOCK / 35 INFO, 5,470 Lean declarations, 506 shared names, 81 Lake external edges, 592 registry artifacts (32 evolved), 2 LEAN-EVIDENCE and 1 LEAN-EXEMPT. The normal and optimized crawler suites each passed 88 tests with zero failures and errors. Exact reports, command outputs, test logs, and digests are in registered evidence `work/cbz-g7-post-pin-refresh-20261217-chat-01a0bbb5/`.

Decision under master §7.4: refresh only the stale snapshot claim; retain the historical twelve-name cut as history, do not invent edges, and keep G7 OPEN because this crawler does not establish elaborated AST/signature/type/theorem/dependency equivalence and the final joint federation run is absent. The active Main #821 documentation lane is explicitly reassigned this follow-up scope: update the G7 status row, append this conflict disposition and decision, preserve exact run evidence, and refresh exact-head hosted status. Required `public-intake` remains an independent protection boundary; no bypass or unchanged retry. Executor OpenAI GPT-6 Codex, delegated for Dylan Roy, chat `01a0bbb5-2fcb-77f0-b78b-4d220ddd7ab2`; no human review is claimed.
