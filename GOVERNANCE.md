# CBZ-0 governance

## G11 report field interpretation — 10 November 2026

A G11 `findings` list records classified scanner observations and is distinct from `failing`, `failing_tools` and `skipped`. Do not describe an empty failing list as an empty findings list. The [source-bound correction](cbz/evidence/g11-python-subprocess-options-20261110/g11-findings-correction.json) retains the original report counts and does not establish a full Layer A audit.


## Prepared Pages offline observer — 10 November 2026

Purpose: independently compare the retained original Pages and metadata ZIPs with the exact prepared receipt, including archive membership, control bytes and the original fingerprint. With the two original ZIPs (`13728153243.zip` and `13728342519.zip`), `prepared-receipt-original.json`, `verify_prepared_artifact.py` and `check_prepared_verifier.py` copied into an isolated directory named by `CBZ_PAGES_STAGE`, run:

```sh
(cd "$CBZ_PAGES_STAGE" && python3 -B -S verify_prepared_artifact.py prepared-receipt-original.json 13728153243.zip 13728342519.zip)
(cd "$CBZ_PAGES_STAGE" && python3 -B -S check_prepared_verifier.py)
```

The originals are preserved in the separately owned contribution evidence archive; the repository contains the receipt, scripts and recorded outputs. This is an exact-input offline observer, not public readback, a deployment check, a full G0 auditor or the final gate pass. The observer passed on the retained originals and its driver rejected an altered receipt, truncated Pages ZIP, truncated metadata ZIP and changed fingerprint domain in each Python mode.

The fixed-input observer does not inspect the live deployment, approve recovery or resolve prepared custody. Its actual original and adverse results are in [the retained record](cbz/evidence/pages-prepared-original-20261110/prepared-verifier-adverse.json). The current post-merge site build failed public readback and retained the receipt; see [the original build log](cbz/evidence/pages-prepared-current-20261110/main810-postmerge-build.log). Main #810's post-merge G11 component results remain bounded source-specific evidence; they do not replace the final G0–G11 pass.


## G11 subprocess operand scope

Python test subprocess references use an explicit operand whitelist: Python `--check-hash-based-pycs` accepts `default`, `always` or `never`; `-W` accepts the six documented simple actions; `-X` accepts `dev`. Other option operands, including shell operands, are not credited. This is a bounded static analysis and does not establish execution. The actual adverse failures, earlier mutation survivors, adapted mutation definitions and local source-bound outcomes are retained in STATUS and native evidence; hosted and final federation gates remain separate.


## G11 interpreter-option boundary

The workflow census only credits bounded interpreter command forms. It refuses Python and shell options with unvalidated operands and does not treat version, help, alternate-code or syntax-only options as script execution. The exact commands and actual source-bound test, mutation and failure records are in STATUS and TOOLING. Static references do not establish execution. The earlier 328 mutation names remain, with one shell `-c` target adapted and its previous bytes preserved. The full current-source and federation gates remain separate.


## Current G11 workflow and origin boundary

The bounded G11 origin verifier records actual pre-cleanup frames and lifecycle state; `tools/cbz/g11_origin_mutation_selftest.py` tests seven origin-guard mutations. `tools/cbz/g11_workflow_formats_mutation_selftest.py` tests 22 bounded workflow and Python-subprocess reference mutations; two earlier definitions were adapted and preserved. Both commands and their normal/optimized modes are in STATUS and TOOLING. The strict JSON path recognizes job-step runs and basic shapes, rejects invalid or duplicate-key input, and reports JSON no-op/parse findings with line 0 when position is unavailable. It is not a full GitHub workflow validator or a proof of execution. The latest per-source executions and failures are retained in STATUS and native evidence; final federation qualification remains open.

## G11 mutation-origin guard: current scope

The old filename-based attribution admitted subject-origin AssertionErrors in actual run 42760114483; retain that failure and treat earlier totals as historical observations only. The candidate `tools/cbz/g11_mutation_selftest.py` captures live code provenance before unittest cleanup and requires selected-body or explicitly enumerated unittest-oracle origin. The earlier local version of `tools/cbz/g11_origin_mutation_selftest.py` exercised five bounded mutations; the current seven-case source is recorded above. Run both normally and with `-O` as listed in STATUS and TOOLING. Local Python 3.12.14 evidence covers 263 original methods, nine origin methods and five origin mutations per mode; hosted and final federation qualification must be observed separately. Synchronous unittest bodies are supported; arbitrary hostile in-process Python is outside the security claim.

## SDGA Task A integration — 10 November 2026

Main #797 integrated the bounded compiled-object inventory and custody controls at `b6be588c82d2256c917b7d26d901085bc90319fb`. The later dated STATUS entry records its source-bound hosted execution, exact normal and optimized commands and limits. The earlier candidate description below is historical. Classification and qualification remain BLOCKED, replay is NOT_IMPLEMENTED, and this tool does not establish scientific acceptance or a final federation gate.


## Observed empty Pages status and recovery controls — 10 November 2026

An authenticated read-only Pages response for the prepared publication had an empty status. It is not evidence of cancellation; the recovery guard must refuse it. The candidate adds a real empty-status refusal case and a selected-oracle mutation that admits that value. Python 3.12.14 passed 34 controls and 38 paired mutations per mode, rejecting three unauthorized assertion origins per mode. This is bounded local engineering evidence; fresh hosted checks are required and no live recovery or final gate follows. Exact commands:

```sh
python3 -B -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
python3 -B -O -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
CBZ_SITE_NORMAL=$(mktemp -d)/mutations
CBZ_SITE_OPTIMIZED=$(mktemp -d)/mutations
python3 -B -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_NORMAL"
python3 -B -O -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_OPTIMIZED"
```


## Normal Pages publisher atomic-head boundary — 10 November 2026

Main #802 replaced the normal publisher's REST ref patch with an atomic
expected-head, non-force update of the fixed receipt ref. Immutable Git
object verification and readback remain required, and an unknown write outcome
requires inspection of the actual ref. Its scoped commands, hosted observations
and limits are in [STATUS](STATUS.md#normal-pages-publisher-atomic-head-candidate--observed-10-november-2026)
and [TOOLING](TOOLING.md#normal-pages-publisher-atomic-head-controls--10-november-2026).
Authenticated platform behavior and publication success are not inferred.
This operation has no mathematical or scientific effect.

## Guarded Pages receipt recovery — 10 November 2026

The recovery path is limited to a canceled prepared Pages candidate with a
matching prior observed/prepared ancestry, live old public bytes and retained
snapshot inventory. It checks the actual failed workflow, authenticated
cancellation, current Main source and exact receipt heads before append-only,
atomic expected-head, non-force writes. Each new receipt names the previous candidate and the actual
recovery observer. A platform failure or disagreement stops the operation;
if a write's readback fails, inspect the actual ref before inferring its state.
Workflow concurrency coordinates
the normal publisher and recovery, not external actors or atomic public reads.
At Main `31bc4c1f`, the normal publisher's separate REST ref write lacked
this guarantee; the later #802 integration above addresses it.
The [status](STATUS.md#guarded-pages-receipt-recovery--observed-10-november-2026)
and [tool registry](TOOLING.md#guarded-pages-receipt-recovery--10-november-2026)
give exact commands, observations and limits. This is neither mathematical nor
scientific acceptance and does not establish the final gates.

## Selected historical text verifier boundary — 10 November 2026

The integrated custody record preserves exact Git head/tree objects and selected changed
head-side text blobs from 430 historical public Main and Math refs: 588 Main
`.lean` blobs and 608 Math `.lean`/`.md` blobs, with 6,867 head/path bindings.
The case-sensitive suffix selection, separately observed defaults, exact
identities and exclusions are in the [custody record](cbz/evidence/public-selected-text-custody-20261110/README.md). It does not
preserve deleted default-side blobs, unchanged files, other suffixes, Gitlink
contents or private refs. Ref currency, semantic uniqueness, proof status,
logical isolation and scientific acceptance are not inferred. No ref is
removed.

A fresh copy of the packaged record checked all 24 checksums, completed four
Main/Math cold readbacks in normal and optimized Python modes, and ran the
specified adverse driver: two clean passes, 30 altered-selection or source
record rejections, four detected verifier-mutant executions and two damaged-pack
rejections. These are bounded source-custody controls, not a complete Layer A
auditor, proof inventory or final G0/G10 gate.

The exact command and tool scope are registered in
[TOOLING](TOOLING.md#selected-historical-text-custody-readback--10-november-2026)
and [STATUS](STATUS.md#selected-historical-text-custody-candidate--observed-10-november-2026).

## Public branch custody verifier boundary — 10 November 2026

This candidate preserves selected public Git objects from 58 captured refs in
seven repositories, including 301 distinct head-side blobs counted per
repository. The source/default reads were separate and historical; Workspace
head `d486c55d` has since merged. The packages do not preserve deleted
default-side blobs, all unchanged branch files or Gitlink target contents.
Object and path differences do not establish unique work, proof or quarantine
disposition, ownership, logical isolation or permission to delete a ref. No
branch or tag is removed. The complete scoped identities, original outcomes and
limits are in the [custody record](cbz/evidence/public-branch-custody-20261110/README.md).
A fresh temporary-copy run checked all 62 packaged checksums, restored the
six-repository tree and selected-blob packs in both Python modes (24 passes),
and ran the four specified adverse drivers. Each Workspace and query pair
observed six clean controls, 28 malformed-report/manifest rejections, four
detected verifier-mutant executions and four damaged-pack rejections. These
bounded controls are not a full auditor, final G0/G10 or scientific review.
From the Main checkout, the bounded verification command is:

```sh
CBZ_BRANCH_CHECK_DIR=$(mktemp -d) || exit 1
cp -a cbz/evidence/public-branch-custody-20261110 "$CBZ_BRANCH_CHECK_DIR/branch-custody" || exit 1
cd "$CBZ_BRANCH_CHECK_DIR/branch-custody" || exit 1
sha256sum -c SHA256SUMS || exit 1
python3 -B -S cold_restore_small_repository_packs.py || exit 1
python3 -B -S test_workspace_branch_tree_adverse.py || exit 1
python3 -B -S test_workspace_changed_blob_adverse.py || exit 1
python3 -B -S test_small_repository_tree_adverse.py || exit 1
python3 -B -S test_small_repository_blob_adverse.py || exit 1
```

## Historical tag custody verifier boundary — 10 November 2026

The source-custody verifiers check fixed observed tag objects, supplied archive
members and Git path bindings. Their commands, observed adverse controls and
limits are registered in [TOOLING](TOOLING.md#historical-tag-custody-verifiers--10-november-2026)
and [STATUS](STATUS.md#historical-tag-custody-and-pages-retry--observed-10-november-2026-0125-utc).
The original optimized-mode false greens and binding failures remain evidence.
Source integrity is not an admitted proof, quarantine, independent review or
complete G0 qualification.

## Historical archive custody — 10 November 2026

Compressed historical catalog and archived PR source bytes are retained with
their original Git identities under `cbz/evidence/foundation-custody-20261110/`.
Their source labels and reviews remain historical. The custody check cannot
admit a proof, an independent review or a quarantine at a current source cut;
the [tooling entry](TOOLING.md#foundation-archive-custody) states commands and limits.

## Lean kernel-option spelling boundary — 10 November 2026

The Lean lexical scanner reports `skipKernelTC` as an A2 violation even when
it is a nonfinal dotted identifier component, including an escaped component.
This deliberately conservative rule also reports read-only member names and
does not resolve aliases, evaluate settings, or certify kernel safety. Run and
verify it using the registered [auditor commands](TOOLING.md#auditor-origin-controls);
retain negative fixtures and actual errors. The pre-correction false negatives
are recorded in [the evidence](cbz/evidence/lean-option-member-20261110/README.md).

## Auditor assertion-origin boundary — 9 November 2026

A mutation kill requires a clean designated baseline and an actual failure
from the selected test body or an explicitly authorized standard unittest
assertion helper. Capture live traceback code provenance before unittest
cleanup and reject missing provenance, subject/helper failures, unexpected
skips, errors and source drift. The recorder's supported domain is trusted
synchronous unittest, not hostile code. Historical filename-based false kills
remain preserved and cannot qualify a future gate. Candidate commands and
limits are registered in [TOOLING.md](TOOLING.md#auditor-origin-controls);
current-head tests and the final federation G0–G11 pass remain required.


The later Math mutation-grader identity defect and its bounded draft correction
are recorded in [STATUS.md](STATUS.md#later-node-inventory-and-pin-observations--9-november-2026).
Their historical kernel evidence and scientific limits are unchanged.

Effective 2026-10-29, by the owner's **MASTER DIRECTIVE — CRYSTALLINE
BASELINE PROTOCOL**. This is the current operational authority throughout
the federation. Earlier owner mandates, freezes, family-review gates,
approval forms and custody ceremonies are historical where they conflict.
Platform permissions and denials remain binding. Historical mathematical
statements, test failures, authorship and verification outcomes are facts;
this governance change does not rewrite them.

## Pinned graph-binding execution — 9 November 2026

The navigation candidate recovers the exact historical #525 Main and Math
Git objects and requires the existing composition test to execute without
skips in normal and optimized modes. Its exact commands, adverse controls,
observed local runs and limited engineering scope are registered in
[TOOLING.md](TOOLING.md#pinned-525-graph-binding-composition) and
[STATUS.md](STATUS.md#graph-binding-recovery-and-pin-observation--9-november-2026).
The original test body and historical binding classifications are preserved.
This does not establish a mathematical, scientific or final-gate outcome.

## Later integrated provenance boundary — 9 November 2026

Main #789 and Workspace #60 integrated the bounded mutation-origin fixes and
the then-current Main pin by ordinary platform-enforced merges. Workspace's
vector mutation grader admits only the selected synchronous unittest bodies
and its explicitly recognized standard unittest assertion helpers. Its
commands, adverse controls, observed source cut and limitations are recorded
in [TOOLING.md](TOOLING.md#workspace-vector-and-pin-checks--9-november-2026)
and [STATUS.md](STATUS.md#later-integrated-origin-and-source-cut-observations--9-november-2026).
An earlier two-private-transport failure is retained; API-reconstructed local
Git objects do not qualify as successful remote Git fetches. No component
result substitutes for the final same-pass federation gates.
Math #559 has since merged after its own current kernel, byte and full-suite
checks; Workspace's earlier Math pin needs a fresh guarded update.

## Current owner source

The latest complete master is preserved [verbatim in this repository](governance/MASTER_DIRECTIVE_20261029_SWARM.txt)
and [in main#686](https://github.com/d6g8k5htny-coder/main/issues/686#issuecomment-6511339492):
36,617 UTF-8 bytes, SHA256
`83ac6552fc6406e95213a1cfd6e8636095215e11aac6e3db473cd42c22275a8b`.
Its team-model sections 1.5, 7.4 and 8 supersede older exclusive-owner and
monitor-specific integration restrictions. Historical decisions retain their
original timestamps and outcomes; the latest directive controls future action.

## Later bounded mutation and Node provenance — 9 November 2026

The previously landed inventory and node-status mutation graders accepted an
equal-but-distinct code object as an oracle in the later adverse probe. The
candidate's identity-based correction, tested stdlib assertion forms,
remaining helper-method boundary, exact commands and observed execution are
in [TOOLING.md](TOOLING.md#later-provenance-and-prepared-node-tools--9-november-2026)
and [STATUS.md](STATUS.md#later-node-inventory-and-pin-observations--9-november-2026).
Do not reclassify historical observations or treat a bounded engineering check
as a whole Layer A audit, final gate or scientific review.

## Inventory mutation provenance — 9 November 2026

The inventory mutation component records actual pre-cleanup traceback code
identities and accepts only selected synchronous test bodies or its finite
unittest assertion helpers as oracle origins. Its scope, commands, adverse
controls, deliberate inner skips and limits are registered in
[TOOLING.md](TOOLING.md#inventory-mutation-origin-recorder--9-november-2026).
Historical false kills and earlier classifier outcomes remain unchanged; a
bounded tool check is not proof of a mathematical or scientific claim.

## Observed freshness integration — 9 November 2026

Main #782 and Workspace #54 integrated through normal expected-head checks.
Workspace #55 subsequently refreshed the Main pin through the same guarded
process; the sequential observation and limits are in STATUS.
Main #780 later landed its bounded source inventory; its mutation classifiers
remain unqualified under the adverse assertion-origin evidence. The inventory
purpose, exact commands, verification and limits are registered in
[TOOLING.md](TOOLING.md#recovered-tracked-source-inventory--9-november-2026).
The sequential source boundary, executed checks, retained failures and
post-merge limits are in [STATUS.md](STATUS.md#observed-integration-boundary--9-november-2026).
The selected-body provenance rule below is now used by the landed freshness
mutation component; its old false kill stays historical. No scientific review,
whole Layer A clearance or final G0–G11 pass is implied. A subsequent Main
merge requires a guarded Workspace pin refresh, and actual platform
protections remain binding. The retained T10 field-shape probe is evidence
only: nonempty fields cannot establish a mathematical obstruction or logical
isolation, and missing procedural review alone is not a mathematical blocker.
Its exact commands and limits are in [TOOLING.md](TOOLING.md#t10-structural-readback-probe--9-november-2026).
This section supersedes older dated statements about current tips below.

## Freshness mutation provenance candidate — 9 November 2026

An assertion is an admissible kill for the node-status freshness mutation
experiment only when the selected synchronous unittest case actually ran and
the pre-cleanup traceback identifies the selected body or explicitly captured
standard assertion code as the failure origin. Subject, helper, callback,
lifecycle, runtime, skip, malformed or incomplete outcomes do not qualify.
The prior grader's real subject-origin false kill remains recorded and its
historical results are not rebound. The new bounded control's purpose,
commands, verification and limits are registered in [TOOLING.md](TOOLING.md)
and its current observation in [STATUS.md](STATUS.md). These controls are not
an adversarial process sandbox or mathematical/scientific review.
Workspace #53's guarded merge pinned then-current Main `6ab126be…`;
the freshness repair was a draft at that earlier observation. Later integration must use
fresh heads and normal required checks, preserving the recorded platform
failures. Older dated descriptions of current tips below are historical.

## Navigation history guard candidate — 9 November 2026

For history-backed reader checks, the navigation workflow must obtain the
required Git history and reject a missing, skipped or incomplete selected
reader suite. Preserve the full discovery log and a separate selected-suite
log, including failures; do not treat a successful but skipped suite as a
source-identity pass. The candidate's focused adverse controls and bounded
mutation observations are recorded in
[STATUS.md](STATUS.md#navigation-history-candidate--9-november-2026) and
[TOOLING.md](TOOLING.md#navigation-history-guard-candidate--9-november-2026).
This engineering rule neither changes mathematical requirements nor awards a
final regression or federation gate. Hosted execution was not yet observed
when this record was made and must be checked for the actual current head.

## Current integrated v139 checkpoint — 9 November 2026

The current serial boundary is signed Main merge
`ed5d83b7eff354cd7025117f4d2371422acd816b`, tree
`87fdabafadfdb1ee2b766222b6d0c313de8d9a89`, and signed Workspace merge
`7019083126d3e9fb732447dee5c2895d8c5b7475`, tree
`5d591958e516a582367deb4433cbedf300207d7d`, whose Main gitlink is exact.
Math- remains `f532c3e2d91a0c7679a37c733741660917a9b21b`; durable v139 is bound by
[STATUS.md](STATUS.md#current-integrated-v139-binding--9-november-2026).

Normal protected pull-request integration, exact-head checks, expected-head
guards and signed merge custody remain mandatory. Procedural review-window or
family-quorum absence is not a mathematical defect and does not manufacture a
platform block under the current owner directive. Reviewer lineage must still
be reported truthfully: the G11 component execution is author-observed, and no
independent engineering or scientific review is invented.

Failures remain first-class evidence. The landed Main workspace workflow's
HTTP-504 Elan-download failure on attempt 1 is preserved alongside the
successful targeted retry on the identical signed commit. A successful retry
does not erase the earlier outcome. Because 25 regression tests remain skipped
and the full gate matrix was not rerun together, neither full-regression 100%,
final federation G11 nor any CBZ criterion is awarded. Any later Main merge
requires a guarded Workspace pin refresh before current-tip agreement can be
claimed.

## Current G11 tool-surface closure checkpoint — 9 November 2026

The candidate begins at signed Main default
`848cd66bbf4a73e77a6f3e1fff64ce4796150f6d`; Workspace default
`24c7c72c342d9b66275bfc5b30d3ae5df4ed55cf` pins it exactly. Durable v138
and exact recovery identities are bound by
[STATUS.md](STATUS.md#current-g11-tool-surface-closure-candidate--9-november-2026).

The same source-preserving retirement rule used for earlier unsupported
historical drivers applies to the final thirteen current-tree G11 failures:
no current executable consumer, exact native recovery identity, unchanged
historical plans/reports/failures/authorship, fresh committed-tree normal and
optimized censuses, auditor controls and adverse mutations, and complete
regression replay. The exact deletion tree passes the bounded G11 component
with 69 tools and zero unresolved or production findings. That component pass
does not award the final federation G11 gate: 25 regression tests are skipped,
Lean/kernel/axioms and the other gates were not replayed, and G0--G11 were not
run together. A later Main merge requires a guarded Workspace pin refresh.

## Current G11 Atlas consolidation checkpoint — 9 November 2026

The candidate begins at signed Main default
`31150f4a0736cb79bf33e366b6b725b061126000`; Workspace
`83623bff94918021a00d8f42c9618dc549015d6c` pins it exactly. Durable v137 is
bound by
[STATUS.md](STATUS.md#current-g11-atlas-driver-consolidation-candidate--9-november-2026).

A documented historical executable still receives no G11 or A8 credit unless
the current exercise graph actually reaches it. A driver with no current
executable reference or exercise may be retired only after current-tree
reference analysis, exact native blob/size/digest recovery, preservation of
all historical plans/reports/failures/authorship, fresh committed-tree censuses
in both modes, the auditor unit/adverse suites, and complete regression replay.
Applying that rule to the eight Atlas drivers named in STATUS reduces the
current residue to 13 without manufacturing green: the exact censuses still
exit 1 and both complete discoveries retain two Chromium errors and 23 skips.
G11, regression 100% and every CBZ criterion remain false or unawarded. A
future Main merge again requires a guarded Workspace pin refresh before final
current-tip agreement can be claimed.

## Current G11 consolidation checkpoint — 9 November 2026

The current candidate begins at signed Main default
`7712277ced9170c8d61d8f324319f40177c145b1`. Workspace default
`6064d7b96eb60f5f4e50f410c89c1f0dee813a52` pins that exact Main revision;
the latest organization-visible open-PR search returned zero. Durable v136 is
bound by
[STATUS.md](STATUS.md#current-g11-consolidation-candidate--9-november-2026).

An undocumented, unreferenced historical executable must not remain an
operational tool merely because a frozen evidence manifest records its former
byte identity. It may be retired only after current-tree reference analysis,
exact native blob/size/digest recovery, preservation of the historical record,
fresh committed-tree census in both modes, and the G11 control and mutation
suites. That rule retires the two named Atlas drivers without awarding A8,
G11 or any Layer A criterion. The exact candidate retains 21 tools and exits 1;
the complete regression also retains two managed Chromium errors. G11 and
full-regression-100% therefore remain false. A later Main merge again requires
a guarded Workspace pin refresh before current-tip agreement can be claimed.

## Current G11 retirement checkpoint — 9 November 2026

The current candidate begins at signed Main default
`e18798544f16479436283d71689ae635a1817b20`. Workspace default
`400e03ca5f154e8d236e7126ea1525e78b3b595c` pins that exact Main revision;
the latest organization-visible open-pull-request observation returned zero.
Durable checkpoint v135 is bound by
[STATUS.md](STATUS.md#current-g11-retirement-candidate--9-november-2026).

Operational tools must not receive G11 or A8 credit merely because another
tool imports a helper from them. The unsupported historical Atlas formal
browser acceptance driver is therefore retired from `tools/`, recoverable by
its exact blob and ancestry recorded in STATUS and DECISIONS. Its two live
consumers retain only their byte-identity helpers and their existing current
runner/adverse coverage. The exact candidate census retains 23 tools and exits
1, so G11 remains FAIL. This retirement changes no Layer A rule and awards no
CBZ criterion. Any later Main integration still requires a guarded Workspace
pin refresh before current-tip agreement can be claimed.

## Current serial checkpoint — 9 November 2026

The current candidate begins at signed Main default
`6deca3198c4b11b2d1208df904f5b942cd3e4bfb`. The latest sequential Workspace
default `a3d4c50b8b94ae1e02a032f68c5411007d695fa0` pins that exact Main commit,
and the latest organization-visible pull-request observation returned zero.
Durable checkpoint v134 is bound by
[STATUS.md](STATUS.md#current-serial-integration-correction--9-november-2026)
and [Main #684 comment 6730912447](https://github.com/d6g8k5htny-coder/main/issues/684#issuecomment-6730912447).
Its current G11 census still has 24 retained tools and exits 1; the full local
Main regression remains non-green at the recorded managed-Chromium socket
boundary. Therefore this checkpoint changes no Layer A rule, awards no CBZ
criterion, and does not authorize a CBZ-0 claim. Merging any later Main change
requires a guarded Workspace pin refresh before current-tip agreement can be
claimed again.

## Mission and authority

The sole mission is Clean Baseline Zero (CBZ-0), not additional research.
Agents may build, repair, replace, integrate, archive or remove operational
material needed for that mission. No owner question, selection, approval,
external review quorum or waiting period is required. Resolve ambiguity
conservatively for mathematical rigor and aggressively for consolidation.
Coordinate independent tasks without blocking on a peer's approval.

Priority: Layer A; CBZ-0; reduced maintenance; cold-start legibility;
auditor soundness; speed; aesthetics. Select work by closure, unblocking
and maintenance benefit, less effort and ten times the rigor risk. On
conflicts preserve the mathematically stronger valid result; prefer the
simpler operational structure; combine compatible work. Archive a genuinely
incompatible alternative with its exact boundary and evidence.

## Layer A: immutable

1. No logical placeholders or stubbed theorems presented as closed.
2. No unverified axiom injection.
3. No floating-point certification of mathematical bounds: exact rational
   or justified interval/real reasoning only.
4. Never loosen a mathematical bound to pass a check.
5. Preserve failing tests; repair or isolate them with a written boundary.
   Consolidation requires evidence of redundancy under a stricter proof.
6. Mark conclusions relying on unsatisfiable hypotheses in the proof index.
7. Every status statement must describe observed source/build/audit state.
8. Certifying tools require their own tests, including adverse mutations;
   they must not skip cases silently or manufacture a passing result.

Kernel verification establishes only its exact formal statement and
declared axiom dependencies. Prose review, finite algebra checks, hashes,
merges and engineering CI cannot establish kernel closure or a stronger
mathematical interpretation.

## Layer B: operational statutes

- **B-001 (2026-10-29):** Canonical federation authority is this file;
  `STATUS.md` is the complete cold-start entry. `PROOF_INDEX.md` records
  exact CLOSED/kernel evidence or QUARANTINED boundaries. `TOOLING.md`
  registers mission tools; `BASELINE.md` binds snapshots, commits and gates.
  Rationale: replace dispersed procedural approval chains with reproducible
  evidence. Scope: all in-scope repositories.
- **B-002 (2026-10-29):** Decisions are append-only in `DECISIONS.md`.
  Date, phase, layer, action, rationale, reversibility and evidence are
  required. Discovery evidence is timestamped and source-bound; a changing
  federation is not represented as an atomic observation.
- **B-003 (updated 2026-10-30):** Agents share accountability for CBZ-0.
  Ownership identifies the actual writer and current source scope; it is a
  coordination hint, not an exclusive lock or approval gate. Preserve compatible
  active work, communicate exact file/ref scopes and use guarded updates.
  Reassign or absorb blocked work explicitly in the decision ledger.
  Canonical documents remain single coherent surfaces; no agent identity,
  including a shared `/root` label, confers exclusive integration authority.
  Rationale: implement the owner's dynamic team model without silent overwrite.
- **B-004 (2026-10-29):** Snapshot before recoverable/destructive operations;
  one extra verification cycle before irreversible published history work.
  No silent deletion. Preserve removed material in a documented tag,
  recoverable archive or bundle. No history rewrite is needed merely for
  aesthetic cleanup.
- **B-005 (2026-10-29):** A gate is PASS only after its command ran and its
  output and exit were observed at the recorded source. Source-only checks
  and historical hosted receipts must not substitute for fresh execution.
  Final CBZ gates must all be observed in one final run.
- **B-006 (2026-10-29):** An auditor certifies only the properties and
  domain its implementation and adverse tests establish. Explicitly
  report unsupported claims or cases; never call them proven by a lexical
  scan. Quarantine classifications do not erase detected hazards.

## Quarantine

Every proof quarantine records an ID, title, exact source location, Layer A
status, exact proven/unproven boundary, mathematical blocking reason,
attempts, resumption cost, isolation, owner `none` and maintenance `zero`.
Closed formal code must not import a quarantined logical dependency.
Quarantine is dormant until deliberately reopened. No new research is
authorized merely because a quarantined question exists.

## Execution and termination

Discover all repositories/refs/PRs/proofs/CI/admin material and tool gaps;
write the inventory. Finish or quarantine obligations, integrate compatible
work and archive obsolete ceremony. Run G0 through G11; repair discrepancies
at source. Publish the canonical handoff and perform a fresh-clone test
using `STATUS.md` alone. Each iteration must make a measurable change;
after two no-op iterations diagnose and change strategy.

Do not declare CBZ-0 until all twelve owner criteria are observed together:
clean Git, no dangling deliveries, all proofs closed/quarantined, no Layer A
violations, all regressions green, Lean/kernel/axioms green, mutation target
met, pins consistent, tools documented/verified, canonical surfaces truthful,
cold-start reproducibility and complete decisions/no administrative residue.
A resource-limited terminal state must explicitly be a Partial Baseline,
with precise isolated residue and unmet criteria; it must never be called
CBZ-0.

## Tool registry

No new certifying tool has yet been admitted by this mission. Existing tools
are being inventoried against their actual tests and execution coverage.
Mission tools must be finished, documented with exact usage and verification,
and registered here and in `TOOLING.md` before final admission. Tools are a
means to closure, never a reason to open a general infrastructure project.

### G11 bounded static-attribution repair

**Registered 2026-11-06; review-repaired through 2026-11-07; G11 admission remains
pending.** The repair at source commit
`8038863c04cc96acfcfc0d2953ab8575ccce213e` (parent
`d962c4e1593cd3b35d655aee9c7a582da6b63ca3`, tree
`de8e2c664116803643cfda2f324756e7716c57af`) extends the existing bounded
G11 census only far enough to recognize explicit tool paths delivered to
trusted Python execution/loading APIs or named Node child-process imports.
Run `python3 -B -S [-O] -m unittest tests.test_g11_census`,
`python3 -B -S [-O] tools/cbz/g11_mutation_selftest.py`, and then
`python3 -B -S [-O] tools/cbz/g11_census.py --rev <commit> --json <path>`.
The hosted tree was qualified locally at exact-tree commit
`1616b31889a8b242ff6950dbd7af4d437e54648c`. Fresh execution passed 256/256
controls and killed 321/321 designated mutants in each mode with zero skips;
the sealed
mutation-inventory SHA-256 is
`d7021d5cc7e464c423335c7b56b67b5ef1844c09865683d728a998e1661a5652`.
The normal and optimized mutation receipts are byte-identical, 199,677 bytes,
SHA-256 `367a13fed18c0880fcc73590ffb1f615bb48ba1baf76ecc621f427637f31f687`.
The exact-tree normal and optimized whole-tree reports were byte-identical
(SHA-256
`bcd9605e448a4e3d121f8e9a03733190f376367e5c2ab690b17a90675605ef8f`,
56,059 bytes each):
zero production findings and 32 retained tool candidates, so both
census runs correctly exited 1 and G11 remains FAIL. The latest bounded rules
include helper-mediated possible effects in unresolved Python branches, reject
quoted JavaScript import text as trusted process provenance, and require a
reachable JavaScript URL initializer before recording its binding. The
function-scope control executes the defining helper and still proves that its
local binding cannot escape. Those three review/adverse repairs account for
defects 141–143. A subsequent adjacent adverse case maps
aggregate mutation through a helper parameter back to its caller argument on an
unresolved branch while a positive control proves that local parameter
rebinding stays local. Three later review defects require every enclosing
JavaScript branch to select a call, admit `while`/`for` loop bodies only when a
first iteration is proven, and refuse process calls after direct helper
`return`/`throw`. The repeated parameter-alias report is preserved but counted
once. Two older unresolved review findings additionally capture Python
augmented-assignment targets before RHS effects and defer JavaScript parameter
default initializers until invocation. Three older unresolved findings also
require possible branch rebindings to invalidate Python import identity, direct
`break`/`continue` to terminate the remaining JavaScript loop body, and
unsupported JavaScript `switch` selection to fail closed. Four subsequent
review defects require Python call-target identity to be
captured before argument effects, delimiter-balanced JavaScript parameter
scopes, default-initializer activation only for missing or explicit
`undefined` arguments, and fail-closed unproven `catch` handlers. Three
adjacent controls reject skipped nullish-coalescing operands, regular-expression
literal decoys and calls after terminating completed standalone blocks. The
latest three controls retain unresolved-branch function definition-time
effects, propagate aggregate mutation through a helper-local parameter alias,
and reject optional-call argument activation without a proven call. Five
latest controls interleave chained-assignment stores with target effects,
retain lambda-default effects under unresolved branches, reject optional
property/computed-chain subexpressions without proven evaluation, defer
unconstructed instance-field initializers, and mask regular expressions after
control headers. Four newest controls retain unresolved-branch class
construction effects while deferring method bodies, map helper definition-time
parameter mutation to the bound caller argument, continue optional-chain
suppression through repeated JavaScript property hops, and defer computed-name
instance-field initializers until construction. Three latest controls extend
that optional-chain suppression through computed accesses and intermediate
calls, defer computed-name class/object method bodies, and recognize
semicolonless instance-field boundaries. Three newest controls propagate
class-construction mutation through a helper parameter, reject activation after
an unsupported JavaScript `await`, and balance nested computed method names.
Five newest controls execute destructuring stores leaf-by-leaf from snapshotted
right-hand-side leaf values, preserve later mutation of nested aliased values,
defer quoted class/object methods, delimiter-balance nested computed instance
fields, and refuse to classify executable class static-block assignments as
deferred instance fields. Three latest controls unpack nested Python targets
only when reached, defer quoted and numeric JavaScript instance-field
initializers, and apply direct termination inside executable class static
blocks. Extended numeric literal field names are also deferred, while a
terminating static-block `throw` still evaluates its operand before the
unreachable tail is suppressed. Four further controls map mutation through an
omitted mutable-default helper parameter, discover parameter aliases inside
nested helper statements, defer numeric-name class/object methods, and treat
`static = ...` as an instance field rather than a modifier. The then-current
distinct defect total was 200. Definition-time mutable-default identity remains attached to the
captured object after the default-expression name is rebound. Helper aliases
assigned in branch statements select only a literal branch's origin and retain
the union of possible origins for an unresolved branch. Mutation origins are
snapshotted when each aggregate mutation executes so a later local rebinding
cannot erase the possible caller effect. Captured-default invalidation recurses
through nested aggregates and invalidates identity-sharing external aliases.
Mutation-time and final helper-alias origin sets are unioned rather than made
mutually exclusive, and value-bearing annotated assignments preserve formal
alias provenance; annotation-only assignments do not mutate a binding.
Nested helper mutations are recorded against the formal-alias set present at
their exact call site, and recursive helper graphs consume a precomputed,
signature-checked per-call mutation map rather than recursively re-entering the
collector. JavaScript class bodies are located only after balanced parenthesis,
bracket and nested heritage-expression braces. The first native implementation
at `3f3dc9166a79b7d0bb7ec97b6422621a7da90f85` failed both whole-tree censuses
with `RecursionError`; it remains a preserved failure and is not credited. The
stronger call-site repair made the older defect-196 union mutant equivalent, so
that mutant is explicitly retired while its historical regression control is
retained. Six further repairs close defects 201–206: class-body discovery skips
nested braced class/function expressions in a heritage expression; helper
mutation collection visits ordinary and annotated assignment right-hand sides
before rebinding the target; multiline computed JavaScript names use balanced
delimiter discovery; malformed or unbalanced class structures fail closed;
valid private names such as `#class` and `#function` do not impersonate
expression keywords; and reserved words inside import/export specifiers do not
invalidate otherwise live module execution. The assignment mutants preserve
right-hand-side traversal while changing only the incorrect ordering. Earlier
319/320-case mutation attempts did not meet that exact adverse contract and
receive no credit. These additions bring the distinct review/adverse total to
206.
The bounded rules also
evaluate executable assignment-target subexpressions before rebinding; apply
possible-effect invalidation to unresolved comparison suffixes and unresolved
eager-comprehension bodies/guards without awarding execution; keep uninvoked
JavaScript class/object methods deferred; and exclude dead literal-true
`else` arms. Dynamic JavaScript property-method invocation,
custom/inherited/async `unittest` behavior, and general dynamic comprehension
semantics remain outside the supported domain. The bounded rules also apply
possible effects from unknown Boolean operands and unknown wrapper
branches, require complete URL initializers, select only proven JavaScript
conditional-expression arms, preserve aggregate string values only when the
inputs are already strings, reject direct helper calls that do not statically
bind required arguments, and resolve nested-closure names from enclosing owned
scopes before any module fallback. They also require wrapper calls to satisfy
their signatures, invalidate possible effects in unknown conditional
expressions and stale import identities after assignment expressions, preserve
tuple rebinding semantics, and keep unbraced literal-false branches and concise
arrow bodies deferred. Annotation-only statements preserve imports; helper
frames bind positional, keyword, default, variadic-positional and
variadic-keyword aggregates by identity; supported `unittest` class/test
lifecycle methods execute in bounded runtime order; quoted URL declarations
are not bindings; and mutable URL-object aliases fail closed on escape. These
are the adverse-tested limits of the bounded analyzer, not general Python,
`unittest`, or JavaScript semantics. They
also preserve actual event order across multiline statements and loops, isolate
class and repeated-helper runtime frames, accept subprocess calls only with one
ordinary argv positional argument and no effective shell/executable override,
require the intrinsic unshadowed JavaScript `URL` constructor with unmutated
provenance, and admit only proven single-literal JavaScript short-circuit call
paths. Dynamic or compound cases remain fail-closed rather than receiving
manufactured execution credit. The review repair rejects
stale helper, wrapper and static bindings across unproven exception effects,
including exception target names; comprehension-body credit from unsupported
non-iterable literals; script selection after unknown, attached command-mode,
or exit-only interpreter options; stale values after assignment expressions or
nested aggregate mutation; decorated forwarding-wrapper registration; and URL
credit outside child-process command/file and literal argv positions. It also rejects
possible stale bindings after unproven exception branches, wrapper evidence
from those branches or from empty/unconsumed comprehensions, execution after a
terminating `finally`, outer URL provenance hidden by a destructured lexical
binding, and helper-local treatment of `nonlocal` static assignments. It also rejects
generator-method object creation, comprehension-target leakage from outer
bindings and unreachable Boolean operands during wrapper discovery. It also rejects
interpreter command-mode payload arguments and unreachable wrapper bodies,
binds JavaScript references only inside the selected child-process call,
stops absolute-parent traversal at the filesystem root, and recognizes
reachable function-local process imports. Static attribution is not runtime
execution, completeness of arbitrary Python/JavaScript semantics, Layer A
clearance or scientific evidence. Tuple/list assignment targets are bound only
to their corresponding resolved values; unsupported destructuring is left
unresolved rather than credited as one aggregate. Wrapper parameters lose
forwarding status after reachable rebinding, unresolved local names cannot
inherit module-level path values, and quoted or property-only JavaScript names
do not count as binding expressions. Wrapper arguments use the same
interpreter command-mode filter as direct process calls; augmented assignment
replaces or clears the prior static value; and a property call cannot match a
named child-process import. Unresolved sequence elements preserve their command
position: an unknown value before a candidate tool refuses attribution, while a
dynamic suffix after a statically selected tool does not erase that proven
prefix. Boolean `or` uses left-to-right short-circuit semantics; local callees
cannot inherit module wrappers; quoted JavaScript call text is masked; resolved
starred command elements, `unittest` lifecycle methods and trusted
`spec_from_file_location`/`run_path` wrappers are recognized. These are bounded
static facts, not runtime or scientific certification. Class methods remain
separate from bare module wrappers; statically known conditional expressions
select one branch, while unknown alternatives earn only intersection evidence;
and a JavaScript URL binding loses provenance after an intervening assignment.
All `pathlib.Path` constructor components must resolve before a path is
credited; a subscript or slice assignment clears the root static aggregate;
and a named child-process import is not credited inside a function whose
parameter shadows that import. Interpreter mode switches are rejected only
before script selection, so later `-c`/`-m` tokens remain program arguments.
Element and slice writes invalidate wrapper forwarding as well as direct
aggregates; helper-local invalidation cannot fall back to a module binding;
and JavaScript default initializer references are not parameter bindings.
Recognized interpreter options consume their operands before script selection;
element writes invalidate every identity alias of a resolved command list; and
a function parameter shadowing a JavaScript URL binding blocks the outer
binding inside that function.
Supported command-list mutator calls invalidate the root binding and its
resolved identity aliases before direct or wrapper attribution. A same-function
JavaScript declaration shadows a named child-process import throughout that
function, and a function-local `new URL` declaration is visible only inside its
own function. The recognized mutator methods and function parser are explicit
bounded rules, not a claim of complete Python or JavaScript semantics.
Writes through aliases of wrapper parameters invalidate their shared
forwarding provenance. Reassignment of a wrapper name invalidates the recorded
wrapper before subsequent attribution. JavaScript callee resolution checks
declarations in every containing function, not only the innermost scope.
Wrapper discovery stops scanning a statement sequence after an unconditional
`return` or `raise`; unreachable process calls therefore cannot prove
forwarding. Calls made from deferred functions use the caller's activation
point when deciding whether a module wrapper has been defined or reassigned,
instead of treating the nested call's lexical line as module execution order.
When a later function definition is not a forwarding wrapper, it clears an
earlier same-named wrapper registration. List augmented assignment preserves
the resolved list object's identity so subsequent mutations through aliases
remain visible. JavaScript process calls inside literal-false branches or
uncalled named helpers are not execution evidence. These three review
counterexamples have dedicated adverse controls and designated mutants.
Deferred Python bodies are evaluated in activation order, so later module
assignments cannot rewrite an earlier invocation's static value. JavaScript
helper calls require a reachable chain rooted at module execution; callbacks
are roots only when passed to the imported `node:test` identity. That explicit
positive rule restores the actual `tools/museum_conditionals.mjs` test path
without admitting arbitrary callback APIs. The intermediate 30-tool census is
preserved as a diagnostic rather than rebound.
At Python branch joins, bindings written under the supported `is None` guard
are invalidated rather than combining mutually exclusive states. A
`node:test` callback root is admitted only when the registration call is
itself reachable from module execution, and only when the registrar still
resolves to the unshadowed imported identity. These bounded rules have
dedicated adverse controls and designated mutants.
Each supported cache-guard alternative starts from an isolated fail-closed
binding environment before the join invalidates alternative writes. Reachable
Python helper bodies are expanded at their call position, so their binding
effects precede the caller's continuation. These are bounded source rules,
not general symbolic execution.
Declared `global` writes update module bindings, element/slice deletion
invalidates resolved command aliases, and JavaScript helper reachability is
discarded after the helper binding is replaced. Each rule has a dedicated
adverse control and designated mutant.
Deletion inside a forwarding wrapper invalidates its forwarded provenance;
declared globals are excluded from helper-local static-shadow bindings; and a
JavaScript helper call resolves the nearest lexical declaration before module
helper reachability is admitted. These bounded rules likewise have dedicated
adverse controls and designated mutants.
Captured sequence values propagate through supported list concatenation.
Ordinary helper expansion stops after unconditional termination, including a
selected literal branch. Destructured JavaScript lexical declarations are
included in imported-callee shadow resolution. All three bounded rules have
dedicated adverse controls and designated mutants.
Named operands in supported concatenations retain their evaluation-time values
before later operand effects can rebind the source name. Selected Python
branches stop traversal after definite termination inside the branch.
Semicolonless JavaScript lexical declarations shadow imported child-process
callees under ASI. These three bounded rules also have dedicated adverse
controls and designated mutants.
Sequential calls to the same Python helper are each expanded, while a scoped
active-call guard bounds direct recursion. A declared `global` reassignment
invalidates the module-level helper identity used by later calls. Literal
Boolean short-circuiting excludes operands that cannot execute. These three
bounded rules likewise have dedicated adverse controls and designated mutants.
Literal conditional expressions traverse only the arm selected by a proven
condition; unknown conditions establish neither arm. Async helper definitions
are not registered as synchronous executable helpers, so coroutine creation
alone cannot credit their bodies. The census does not attempt general coroutine
activation analysis. Both fail-closed rules have dedicated controls and mutants.
Async forwarding wrappers and generator functions likewise do not establish
body execution from object creation alone. Comprehension bodies require
statically established iteration, generator-expression bodies require actual
consumption, chained comparisons stop after a proven false prefix, and
JavaScript `const`/`let` URL bindings remain inside their lexical brace range.
Each boundary has a dedicated adverse control and designated mutant.
Forwarding-wrapper discovery follows literal conditional-expression
reachability. A wrapper reassignment declared `global` or `nonlocal` targets
the destination scope and is ordered by actual execution, not its helper-local
source line. Lambda construction evaluates defaults but defers the body, and a
declared `nonlocal` helper reassignment invalidates the nearest enclosing active
helper identity. These four bounded repairs have five dedicated controls and
six designated mutants; they do not claim general Python execution semantics.
Wrapper discovery evaluates call-argument effects before forwarding, applies
the bounded chained-comparison short-circuit rule, and refuses unproven
exception-handler/`else` paths while retaining `try` and `finally` execution.
These three rules have dedicated controls and mutants and do not establish
general exception-flow analysis.
Python call-argument helper effects precede attribution of the enclosing call,
reassigned Python helpers lose their former bodies, and deferred JavaScript
helpers validate module URL bindings at reachable activation points. These
bounded rules have dedicated adverse controls and designated mutants.
Python call arguments retain the value observed at each evaluation point while
later in-place aggregate mutation invalidates shared provenance. Assignment
RHS expressions execute before their targets replace active helper bindings.
Both bounded rules have dedicated adverse controls and designated mutants.
List and tuple elements retain the static values observed in left-to-right
evaluation order before later element effects can rebind their source names.
JavaScript declarations in a containing module-level lexical block shadow a
same-named imported child-process callee. Both bounded rules have dedicated
adverse controls and designated mutants.
The stricter source newly exposes `tools/atlas_formal_source_bridge.py`; the
earlier 28-tool result remains historical and is not rebound.

### Empirical statement check for core-Lean arithmetic skeletons: bounded registration

**Registered 2026-11-01 14:40 UTC; amended 2026-11-06 after main PRs #742, #743 and #752; global
admission of the empirical layer remains pending.**
[main PR #726](https://github.com/d6g8k5htny-coder/main/pull/726) (merged
`d0d384b18a409ed51061458287dde22816782210`) supplied `tools/cbz/statement_fuzz.py`;
[#742](https://github.com/d6g8k5htny-coder/main/pull/742) (merged `d479620b`),
[#743](https://github.com/d6g8k5htny-coder/main/pull/743) (merged `fe327e02`) and
[#752](https://github.com/d6g8k5htny-coder/main/pull/752) (merged
`a7295bf20741c111da06d72faa846536ff76fa1c`) extended it. Current source at that merge:
`tools/cbz/statement_fuzz.py` (blob `6e7d6c1ecd489bcddf5f3b819ed6a9327fcda4a6`, SHA-256
`78ec967a2a2957a203c57b412769d7685f9d953817b5173d4102a813c7120f1d`),
`tests/test_cbz_statement_fuzz.py` (blob `daab0995bdbd0e4779ba2c4b336a2eaf53a6c22b`, 86 tests) and the run
records under `cbz/evidence/g12-statement-fuzz-01n/`. History: the 2026-11-01 registration bound tool blob
`020cb194` (35 tests; hosted run 41242533228 / job 124659189973) with coverage main `formal/` 31/31 PASS at
`4712fc13`, #740's candidate `formal/` 59/59 PASS at `43b10c6f`, Math- `formal/` 63/63 UNSUPPORTED at
`19a55750`; those receipts stay under the evidence directory and in Git history.

Purpose: the addendum's empirical layer for *statements*. Kernel verification is not strengthened by
sampling, so the tool reads each Lean statement and the package's own `def`s — by Lean-qualified name,
resolved from the statement's namespace outward and through its `open`s, with definition bodies evaluated
in their own declaration scope — in an exact interpreter: Python integers, `Fraction`, and the
multi-quadratic field ℚ(√d₁, …, √dₖ) for `Real.sqrt`; a float anywhere is an assertion failure. Lean-core
and Mathlib conventions are implemented where they differ from naive arithmetic: `Nat` truncated
subtraction, totalized division (`x / 0 = 0`, `x % 0 = x`), Euclidean `Int` `/` and `%`, `0⁻¹ = 0`,
`Real.sqrt x = 0` for `x ≤ 0`, exponents typed on their own (`rightact%`), ascriptions elaborated at the
ascribed type, numeral typing by the `binop%` maximal-type rule. Verdicts, fail-closed: **PASS** — a closed
statement (finite quantifier domains enumerated) evaluates true exactly; **CORROBORATED** — a statement
with binders before the colon (ℕ ℤ ℚ ℝ under decidable hypotheses; measure-theoretic statements on finite
discrete models Ω = `Fin n` with rational weights, tables and subsets) was refuted by no sampled instance
drawn from an exact pathological pool, the hypotheses' own boundary values and seeded rationals — admitted
evidence, never a proof and never PASS; **FAIL** — an exact witness, a misstatement or transcription defect
in the Lean text, never kernel evidence; **UNSUPPORTED**, naming the construct the interpreter does not model
(structures, transcendental functions, finite vectors `Fin n → ℝ`, unbounded quantifiers inside a
statement, `∑`, …). UNSUPPORTED is never upgraded and makes the exit code non-zero; `--admit-corroborated`
admits CORROBORATED into exit 0 and is recorded in the report. Census mode (`--lean-dir`) evaluates every
`theorem`/`lemma` of a directory without a manifest, accounts for every declaration (one the splitter cannot
separate is an UNSUPPORTED target, never an omission) and classifies the UNSUPPORTED reasons.

From a checkout of this repository, run:

```
python3 -B -S -m unittest tests.test_cbz_statement_fuzz -v
python3 -B -O -S -m unittest tests.test_cbz_statement_fuzz -v
python3 -B -S tools/cbz/statement_fuzz.py --package formal --selftest --json <report.json>
python3 -B -S tools/cbz/statement_fuzz.py --lean-dir <directory> --exclude /raw --json <report.json>
```

Self-verification: the 86 tests (tokenizer; Lean semantics with the six Euclidean division goldens of
main#684/6511137449; exact real algebra; sampled binders and hypothesis boundaries; finite models;
qualified-name resolution and declaration scope; declaration splitting; census mode; fail-closed behaviour;
the mutation contract; the real packages) ran on the merge commit of #752 in the hosted `navigation` job
([run 42165008899](https://github.com/d6g8k5htny-coder/main/actions/runs/42165008899), job `127719321978`,
CPython 3.11.18, artifact `research-navigation-42165008899` whose `commit.txt` is `a7295bf2…` and whose
`tests-normal.log` shows the 86 `test_cbz_statement_fuzz` cases `ok` among 2,051) and locally in normal,
`-O` and `-W error` modes. `--selftest` grades every module by the three-class mutation contract:
guaranteed-false mutants must FAIL (each comparison replaced by its negation one conjunct at a time, the
right-hand literal of an equality shifted by one — never `<`→`≤`), truth-preserving weakenings (`<`→`≤`,
`>`→`≥`) must hold, and the manifest's declared negative controls that change a statement must FAIL; an
UNSUPPORTED or errored mutant is a survivor, never a kill, and a stubbed evaluator fails the unmutated
control. Mutants carry the binders, so a class-1 mutant of a sampled statement must be refuted by sampling.
Reviews of record: #726 — same-family 01DKKe
([726/6547986788](https://github.com/d6g8k5htny-coder/main/pull/726#issuecomment-6547986788); one P1
fail-open domain inference, fixed by its follow-on) and different-family Grok Bot agent 12
([726/6548050253](https://github.com/d6g8k5htny-coder/main/pull/726#issuecomment-6548050253)); Codex 01a103c8
supplied the division-semantics controls. #742 — Grok Bot agent 8 (engineering, PASS_WITH_NITS at
`48f3a461`), agent 12 (integration), agent 10 (readback). #752 — Codex automated review in two rounds, four
findings (returned-function parameter types; definitions pooled by short name; declarations the splitter
missed; definition bodies evaluated in the caller's scope), all repaired at `95e5de31` and `55571918` and
answered in their threads; Root (OpenAI/Codex, B-003) exact-head qualification and integration
([752/6676699342](https://github.com/d6g8k5htny-coder/main/pull/752#issuecomment-6676699342)).

Coverage actually observed, per package and cut (receipts under `cbz/evidence/g12-statement-fuzz-01n/`):

| Package | Cut | Targets | PASS | CORROBORATED | FAIL | UNSUPPORTED | Mutation contract |
|---|---|---:|---:|---:|---:|---:|---|
| main `formal/` (SIDE24 + P15 skeletons) | `ec6962ff` (`formal/` unchanged since) | 59 | 59 | 0 | 0 | 0 | 184/184 killed, 24 weakenings kept, 15 declared controls FAIL |
| Math- `formal/` (`ResearchFormalCoreR1`, Mathlib real analysis) | `19a55750` = `dfa9b30a` | 63 | 3 | 56 | 0 | 4 (named measure-theoretic constructs) | 72/72 killed, 6 weakenings kept; receipts at seeds 1 and 2, seed 3 recorded in the evidence README |
| Math- every Lean declaration, 16 groups (census, `--lean-dir`) | `dfa9b30a` | 3,782 | 7 | 128 | 0 | 3,647 (classified by construct) | — |

Gate mapping: G0/G5/G6 use the documented tests and the mutation contract; G8/G9/G11 require this exact
scope, runnable commands and self-verification record. For a CLOSED row on a Lean statement, the field this
registry recognises is `G12: PASS | CORROBORATED | not applicable (<construct>)`, recorded with the report
file's SHA-256 and the `manifest_sha256` (package) or source-file SHA-256 (census) it binds, at the same
source cut as the kernel receipt: PASS and CORROBORATED are statement-level evidence, *not applicable*
keeps the row's kernel status and names the construct, and a FAIL blocks the row until the Lean text is
repaired. A per-record annotation of the #695 literal kernel index on this rule is
`cbz/evidence/g12-statement-fuzz-01n/census_math_dfa9b30a_20261104/g12_annotations_literal_index_82d9e480.json`
(367 records: 34 PASS · 69 CORROBORATED · 264 not applicable · 0 FAIL). None of this adds to or takes from
G2–G4. The recorded gap (an exact-rational interval backend for `Real.exp`/`log`) is narrowed, not
withdrawn: no statement of the registered `formal/` packages uses those functions, but the census classifies
49 declarations as *transcendental function* (33 `Real.exp`, 9 `Real.log`, 4 `Real.cos`, 3 `Real.sin`; 39 of
them in the P15 proofs of `specifications/lean_statement_proofs_20261011`), which therefore carry
`G12: not applicable (transcendental …)`; the other UNSUPPORTED classes are named in the census. This
component installs no global CLOSED guard and does not complete the common final G0–G11 run. Maintenance owner: none; stdlib only, self-contained. Actual executor: Anthropic Claude,
Claude Code session `session_01NMeKEismAyeqgdB4sy2NJU`; the declaration-scope repair of #752 by a successor
lane under the owner's account; scientific effect NONE.

**2026-12-18 bounded interval extension candidate (engineering evidence only).** The isolated candidate branch adds
exact rational enclosures for `Real.exp` and positive-rational `Real.log`. `exp` uses degree-64 Taylor
evaluation after halving to `[0, 1/2]`, the Lagrange remainder `2 r^65/65!` (using `e^(1/2) < 2`),
range squaring, and reciprocal enclosure for negative inputs. `log` reduces a positive rational to
`m·2^k`, `1 ≤ m < 2`, then encloses `log(m)` with the `atanh` series at `y=(m-1)/(m+1)` and its geometric
tail bound, plus `k·log(2)`. Every operation uses `Fraction`; no floating point is admitted. An interval
comparison returns a truth value only when the closed rational enclosures prove it; overlap is UNSUPPORTED.
Exact `exp(0)` and `log(1)` identities remain exact PASS; other true interval-supported closed checks are
CORROBORATED, never PASS. A false result requires ordered certified intervals and is reported FAIL with the
interval certificate. Caps (`|x| ≤ 64` for exp, `|k| ≤ 256` and strictly positive input for log, 100,000
rational bits) fail closed. Nested radicals, `pi`, trigonometric/hyperbolic functions, real exponents,
nonpositive log domains and undecided overlapping comparisons remain unsupported.

The initial 88-test run is retained as historical but is not a valid adverse mutation qualification: a
nested-implication counterexample showed that a comparison-negation candidate can survive because its
premise is impossible. Such edits are now labeled candidates rather than presumed-false controls. The
repaired self-test injects the independently false conjunction `statement ∧ (0 = 1)`, records candidate
outcomes as refuted, surviving HOLDS, or UNSUPPORTED, and tests positive-context truth-preserving weakenings
separately. On the repaired package run, all 59 independent false controls were detected; 184 comparison-edit
candidates were refuted in the six registered modules, with no candidate survivors or invalid evaluations;
24 declared weakenings were accepted and all 15 declared statement controls failed. The regression theorem
itself has two candidate survivors, correctly distinct from its detected false control. Normal and optimized
unit suites each pass 89 tests. Re-run evidence for the repaired source is bound to its exact tree in the
registered run record.
The extension is still only G12 statement evidence. The full federation G0–G11 run
must independently observe each gate on its final bound snapshot; G12 output cannot satisfy, replace or
imply any G0–G11 result, theorem proof, scientific acceptance, or CBZ-0 completion. Existing unsupported
census rows remain unsupported unless separately re-evaluated at a current source pin.
The candidate is not integrated into Main. Publication attempt 1 through local Git failed because no HTTPS
username was configured; that credential path was not retried. The same executor then used the connected
GitHub route to open draft [Main PR #825](https://github.com/d6g8k5htny-coder/main/pull/825) at head
`300b3197317d7a0d2b18c26c92f8c194ab9d3162` with source tree `54c0e0002d73f67e603aab8f0f0f64211fe7809f`.
At the recorded hosted readback, required `Public results intake` run `50276969919` ended
`startup_failure`; ordinary `pull_request` workflows were still in progress. The PR remains draft and no
required check was bypassed. The registered run record binds the exact candidate commit/tree. Actual executor: OpenAI Codex, chat
`01a0bbb5-2fcb-77f0-b78b-4d220ddd7ab2`, working from exact Main base
`a94c8af2182dfccc5549ae92b158b405f4c5de4c`; implementation scope was the checked-out G12 interpreter,
its tests and canonical status/governance/tooling documents, after reading the current owner master, task
board, and active PR heads for reconciliation. Source SHA-256: interpreter
`9e0b382990d7b1818c83e11aa2f5c7a955eabb87336e7c92758e96a18e1e0880`; tests
`ce88e3bff6d0fd252ee2c17cc0c99839d50b4f14e0e78cc9a4c45943887bcda4`. No human review is claimed.
Scientific effect NONE.

### Finite MomentTail empirical component: bounded registration

**Registered 2026-10-30 00:36:59 UTC; global admission remains pending.**
[Math PR #545](https://github.com/d6g8k5htny-coder/Math-/pull/545) supplies
`cbz/finite_moment_tail_20261030/adapter.py`, its self-tests and complete
[CONTRACT.json](https://github.com/d6g8k5htny-coder/Math-/blob/e1cf617b6bc979b75d420f28df17ddad59426522/cbz/finite_moment_tail_20261030/CONTRACT.json)
at head `e1cf617b6bc979b75d420f28df17ddad59426522`, tree
`87cd19c612906a61bca7659fa24e50a3958e0eb3`. This registry entry does not
represent that candidate as merged or update the federation's existing pins.

Purpose: empirical falsification of the finite rational specialization of
`ResearchFormalCoreR1.p02_lm009_moment40_tail`. It uses exact Fraction/integer
decisions for normalized finite laws, signed jet values, any positive r and
epsilon, an actually sufficient fortieth-moment bound, and the strict event.
Actual Lean/test byte hashes are checked before evaluation. Invalid inputs,
false premises, unsupported targets, altered source and empty coverage refuse
success. The two source-file checks do not attest dependencies or run Lean.

From an isolated checkout of that exact Math source, run:

```
python3 -B cbz/finite_moment_tail_20261030/test_adapter.py -v
python3 -B -O cbz/finite_moment_tail_20261030/test_adapter.py -v
python3 -B -m unittest discover -s formal/tests -p test_moment_tail.py -v
python3 -B -O -m unittest discover -s formal/tests -p test_moment_tail.py -v
python3 -B cbz/finite_moment_tail_20261030/adapter.py --source-root . campaign --seed 20261030 --count 10019
python3 -B -O cbz/finite_moment_tail_20261030/adapter.py --source-root . campaign --seed 20261030 --count 10019
```

Self-verification: [run 40980378198, attempt 1](https://github.com/d6g8k5htny-coder/Math-/actions/runs/40980378198),
job `123818653248`, actually ran CPython 3.11.16 on merge
`f38124cbef8f8950dcc59fe0e0155d45cd2b767b` with the same tree. Component
20/20 and original MomentTail 12/12 tests passed in each mode; all six documented
commands exited zero. Each campaign observed the same 10,019 distinct valid
cases with zero violations/refusals. Five implementation mutants produced 20
intended child assertion failures with zero errors across parent/child modes:
three test wrong bounds on valid premises, one tests strict-event output, and
one tests false-premise admission. The latter two are separate semantic/admission
controls, not mathematical bound counterexamples. Artifact `12944860659` was
whole-byte verified against SHA256
`dcf13fa0124c51091731786aec81c03a32b5fe53a8e49f689b1e5901c17f415d`;
its actual source hashes, outputs, counters and child identities were read back.

Gate mapping: G0/G5/G6 use the documented self-tests, unchanged regressions and
adverse controls; the native `finite-moment-tail-self-test` job runs on every PR,
main push and manual dispatch and retains failed outcomes. G8/G9/G11 require
this exact scope, runnable commands and self-verification record. G2-G4 retain
the full axiom/build/kernel requirements, and G7 still requires federation
pins and contextual AST/type/theorem synchronization. This component neither
installs a global CLOSED guard nor supplies the general-real, Gaussian,
weighted/family or remaining unsupported coverage. The full empirical harness,
drift tool admission and common final G0-G11 run remain unfinished.
Maintenance owner: none; self-contained. Actual executor: OpenAI/Codex chat
`01a11d37` with delegated implementation and nonauthor engineering review;
same provider, scientific effect NONE.

## Team structure and coordination

**B-007 (owner expansion dated 2026-10-29):** Operate as a fluid team, not a
sequential coordinator queue. These are mandates, not permanent seats:

| Role | Mandate | Required handoff |
|---|---|---|
| Discovery | Enumerate current topology, obligations, refs, deliveries and gaps | Exact source cut, coverage and unknowns |
| Proof closure | Finish or precisely quarantine existing obligations without new research | Exact statement, hypotheses, kernel/axiom evidence and boundary |
| Tool building | Build the narrow tool needed for closure; include adverse self-tests | Source, commands, exits, supported domain and residuals |
| Verification | Execute the actual gate population and retain failures | Tested composition, raw outcomes and limits |
| Integration | Compose compatible work with guarded, recoverable mutations | Actual integrated source, checks and remaining discrepancies |
| Documentation | Keep canonical surfaces consistent with observed evidence | Source-bound status, runnable commands and team reconstruction |

An agent may change roles or absorb blocked work under the owner's ranking
function. Roles and a shared `/root` alias confer neither exclusive file
ownership nor scientific or organizational independence. Automated checks
and self-review do not become evidence of a broader mathematical claim.

### Conflict protocol

1. Register the incompatibility in [CONFLICTS.md](CONFLICTS.md), with both
   positions, actual actors, source cuts, constraints and affected paths.
2. Apply the hierarchy: mathematically stricter valid content wins for
   Layer A; simpler compliant structure wins for Layer B; combine compatible
   contributions; retain the stronger verified alternative and precisely
   quarantine a genuinely irreconcilable one.
3. Log the resolution, rationale and evidence in [DECISIONS.md](DECISIONS.md)
   before calling it resolved. Preserve the losing work's recovery path and
   all observed failures; no vote, silence or shared account supplies proof.
4. When a conflict class recurs, add a dated Layer B rule here that prevents it.

Agent questions may coordinate work for one work cycle; they are not
approval gates. If a peer is unresponsive or its output is unusable, proceed
with the best source-bound judgment, record the assumption and take useful
work. Do not wait for a human or coordinator. A real platform denial remains
binding; an expected-head guard is race protection, not a permission lock.

### Shared state, handoffs and convergence

Publish current task intent and source changes in the existing ledger and
task-local record. Prepare concurrent reversible changes in isolated branches;
re-read the current tree before mutation and compose rather than overwrite.
A handoff records from-agent, to-agent or available role, task, exact state,
what was done, what remains, discoveries, tools and evidence. The receiver's
actual action is separate from a delivery notification.

At each of the four phase boundaries, reconcile the inventory, conflict
registry and gate evidence, then re-rank work. Phase convergence is an
evidence synchronization point, not a provider quorum or waiting period.
Private or local working files must be represented by an accessible,
appropriately scoped source/evidence handoff rather than invisible state.

### Reconstituting the team

A cold-start agent begins with [STATUS.md](STATUS.md), the exact owner source,
this role table and the decision/conflict records. It discovers the current
federation from pins, manifests and registry edges; assigns the highest-value
closable tasks to available roles; uses isolated reversible work; records
handoffs; and converges on the same final G0-G11 run. The current bounded team observation is in [STATUS.md](STATUS.md#team-and-reconstitution).
The final baseline must record the actual team composition and evidence, not
only this role template.

## Required addendum tools: admission boundaries

The owner's compatible intent-locked addendum requires both an empirical
randomized/pathological falsification harness and a dynamic federation drift
crawler before final baseline lock. Discovery follows active root pins,
dependency manifests and workspace registry graphs, including topology changes.
Neither tool is admitted merely by this requirement or by a green badge.

- G0/G5/G6 require meaningful positive/adverse self-tests and source-bound
  mutation grading. Invalid executions cannot count as kills, and a
  truth-preserving mutation cannot be assigned an unjustified false verdict.
- New CLOSED claims require applicable empirical validation at the exact source
  in addition to kernel, axiom and statement evidence. Empirical success never
  proves a mathematical bound; decisive numerical violations require exact
  arithmetic or justified intervals. Missing or unsupported coverage is explicit.
- G7 includes contextual AST signatures, type definitions and theorem statements
  across declared federation relationships. Lexical equality alone does not
  establish semantic agreement; missing topology cannot silently pass.
- G8/G9/G11 require truthful coverage and limitations, documented runnable
  commands, self-verification and tool registration. The final G0-G11 run remains
  required; separate proposed gate numbers do not replace it.

Implementation and repair continue through the existing mission main#684 and
tool/component task records. This governance change records requirements, not
completed implementations, theorem closure or CBZ-0.

## Restored bounded replay controls

The four Python sources under
`cbz/evidence/kernel/additional/replay-tool/` are restored byte-for-byte from
public commit `260271793f0d53e4348390c5e8708f3280ac4964`, matching their
published SHA256SUMS. The existing README defines use, coverage and limitations;
the Python validator checks transcript consistency and authenticates no execution.

Run `python3.11 -B -S run_mutations.py --output /new/output` from that directory
using Python 3.11.16. The frozen suite contains 31 baseline tests. Preserve its
original reports and logs: the historical runner's `reason_bound_kill` fields
alone do not establish intended-cause qualification. A recorded negative-control
probe showed that it accepts unrelated assertion causes or extra runtime errors
when the expected method header appears. The original six hosted observations
were separately inspected and have their intended causes; they are not withdrawn.

**Recorded mutation qualifier:** `tools/cbz_replay_mutation_qualify.py` is a
separate, bounded post-check; all four historical Python files and SHA256SUMS
remain unchanged. After the historical command, run from the repository root:

```sh
python -B -S tools/cbz_replay_mutation_qualify.py --input /new/output --output /new/qualification.json
```

The qualification output must be fresh and outside the input/source directories.
The optional `--source-dir` supplies the same frozen source set explicitly. The
qualifier pins source, test and runner bytes, recomputes the three mutant-source
hashes, and requires the complete two-baseline/six-mutant population. Every log
must match its full 31-test census, exact recorded exit, no skips/errors/foreign
failures, and the intended final cause. The owned-names mutation checks diagnostic
loss while the module-assignment guard still rejects; it is not a validator-bypass
claim. Duplicate/unknown/missing/nonfinite fields, bool/int exit aliases,
missing/extra/symlink files, altered digests and nonempty stdout are rejected.

Self-verification at the initial source: 14 tests passed normally and optimized
on Python 3.9.6; six source mutants produced named assertion failures in both
modes, with no import/error kills. A separate source-exposed OpenAI/Codex reviewer
ran the 14 tests in both modes and checked the authentic and adverse inputs.
All six wrong-cause/mixed-error probes reject on cause after explicitly labeled
synthetic reported-runtime adjustment; their untouched Python 3.9.6 reports
instead reject at the declared-runtime boundary. These parser checks do not
execute the historical replay program. Exact source and raw records accompany
the task-local review; a hosted result remains bound to its actual source/run.

The `bounded-replay-python-controls` job in
`.github/workflows/cbz-p15-historical-readback.yml` installs Python 3.11.16,
requires both 14-test qualifier suites without skips, runs the historical
controls, then requires the separate qualification output. It retains complete
results on success or failure. The P15 job is unchanged. This binding serves
criteria 6, 9 and 11 only within the recorded scope; it is not actual Lean replay,
whole-federation G0, general grader soundness, or mathematical proof. Actual Lean
controls use the separate documented harness and pinned Lean 4.34.1.

Unsigned internally consistent records do not authenticate execution. This tool
checks recorded consistency; independent native artifact/source custody remains
necessary. The unsupported local Python 3.9 historical-grader failure, synthetic
false-credit cases, source-mutant controls and corrected failed attempts remain
in the evidence. No original test, bound or expected verdict is weakened.
Maintenance owner: none; frozen profile, self-contained. Requalify changed
source/profile inputs; do not convert this registration into global admission.

## SDGA source and declared-protocol library candidate

`tools/sdga_scope.py` is a standard-library Python3.11+ library for fixed SDGA
source extraction, lossless Name encoding, declared JSONL inventory consistency
and receipt-field validation. It executes no Git, process, network, filesystem
read/write or Lean operation. It serves source-bound inspection and tooling
soundness; it cannot authenticate execution, classify complete mathematical
roles or award G2--G4 or CBZ. All returned classification/qualification fields
remain `BLOCKED`, scientific effect `NONE`, and execution authentication false.

From a Main checkout, run its23offline contracts in both modes:

```sh
python3 -B -S -m unittest discover -s tests -p 'test_sdga_scope.py' -v
python3 -B -O -S -m unittest discover -s tests -p 'test_sdga_scope.py' -v
```

The separately mandatory `tests/sdga_source_observation.py` must also run in
both modes after guarding exact Mathf532 commit/tree and setting its three
required source environment fields; missing inputs fail rather than skip.
The read-only `sdga-scope-contract` workflow performs that guard and all four
commands, binding original inputs and99sources and retaining original logs.
See [the design](docs/cbz/SDGA_COMPONENT_DESIGN.md) and
[the exact plan](docs/superpowers/plans/2026-11-09-sdga-task1-scope-classifiers.md).

The final library/source controls passed23pure+1mandatorypinned methods in
both Python modes at composed2ca2824a22af76ce46468b2504cb1ed2e2dbcdbc,
with zero failures/errors/skips. Scoped engineering review addressed the UTC
syntax, empty coverage and precision findings. Every later composed tree must
pass its own current required checks before integration. Initial hosted missing-module failures
remain implementation-absence evidence only. No Lean inventory/replay/axiom
observation is inferred from declared fixture fields. Maintenance owner: none;
this library is self-contained with immutable source profile and explicit
contracts. No source proof, bound, scientific status or gate threshold changes.

## Source-bound real-record freshness companion candidate

`tools/node_status_live_check.py` uses the existing validator, refresh contract
and default authenticated HTTPS observer. It validates four current records
and the complete declared-fresh cohort. An earlier observation reported
`eng.hard-gate` stale; the later source-refresh candidate preserves that
record and a scoped hosted observation checked all four fresh records. The
observer changes no record, source pin, graph, schema, owner or scientific status.

Offline self-verification:

```sh
python3 -B -S -m unittest tests.test_node_status_live_check -v
python3 -B -O -S -m unittest tests.test_node_status_live_check -v
python3 -B -S -m unittest tests.test_node_status_live_cli -v
python3 -B -O -S -m unittest tests.test_node_status_live_cli -v
```

These run23helper and20CLI methods per mode. The original18CLI controls are
preserved; two import-binding controls cover actual package/bytecode shadowing.
After observing their intended RED, the CLI compiles only captured verified
validator/refresh bytes directly, registering the bound validator first. Synthetic observations and owned
temporary Git fixtures earn no live coverage. The CLI binds native run/attempt/
mode, actual checked HEAD/tree and nine selected raw files to committed blobs
before project imports. It accepts only a new external no-symlink output and
uses one authenticated default observer per mode, without injection or retry.

The read-only `node-status-live-contract` workflow gates actual normal/optimized
CLI observations on successful offline controls and retains original reports,
logs and exits. Failed or absent modes earn no credit. A normal live failure
prevents another mode from being attempted. Source/input/HEAD endpoints and
timing are measured; the remote observation window is not atomic.

Usage in the native hosted context (GITHUB_TOKEN provided only to these steps):

```sh
python3 -B -S tools/node_status_live_check.py --root "$GITHUB_WORKSPACE" --output "$RUNNER_TEMP/new-normal.json"
python3 -B -O -S tools/node_status_live_check.py --root "$GITHUB_WORKSPACE" --output "$RUNNER_TEMP/new-optimized.json"
```

See [the design](docs/plans/2026-11-09-node-status-live-check-design.md) and
[CLI contract](docs/plans/2026-11-09-node-status-live-cli-contract.md).
Predecessor dff06396 completed41offline methods and actual live reads per
mode. Source-specific evidence is retained. A fresh review found an unbound
package/bytecode import gap. Its actual RED is retained; the captured-source
repair required fresh43controls and actual live qualification before integration.
On the later tested merge `d06f5a0fcd00d2ae9a12b0c470c1254ac4c5c126`,
hosted job `129622521449` ran 23 helper and 20 CLI tests per mode, and job
`129622838982` observed the four-record cohort in both modes. This is a
source-bound historical observation; fresh checks are required after changes.
The trusted runtime/bootstrap is explicit; this is not hostile-host certification.
Existing dormant history, Q-9002--Q-9005, fullG5 and CBZ remain unawarded.
Maintenance owner: none; standard library plus existing project validators.

## Dedicated pytest bytecode-policy prerequisite candidate

The separate `.github/workflows/pytest-bytecode-policy.yml` prepares a genuine CPython3.11 venv for the existing ten `tests.test_pytest_bytecode_policy.PytestBytecodePolicyTests` methods. It installs only the five pytest-related versions already declared in `tools/hypergraph/requirements.txt`, using `tests/pytest-bytecode-requirements.txt` and exact primary metadata recorded in `tests/pytest-bytecode-dependencies.json`. Ordinary-suite `-S` and all existing assertions remain unchanged; the intentional dirty-bytecode adverse control is retained.

In the prepared hosted venv, the fixed population commands are:

```sh
PYTHONPATH="$POLICY_PURELIB" "$POLICY_VENV/bin/python" -B -S -m unittest tests.test_pytest_bytecode_policy -v
PYTHONPATH="$POLICY_PURELIB" "$POLICY_VENV/bin/python" -B -O -S -m unittest tests.test_pytest_bytecode_policy -v
```

The workflow requires exact ten-body identities and zero skips/failures/errors per mode, actual same-venv `-I` pytest children, native source/runtime identities before/after, and original acquisition, runtime, child, log and exit evidence. Its immutable run/attempt artifact uploads on every conclusion. Source review passed; hosted job `129614618042` ran the ten unchanged methods in both modes without reported skips on tested merge `fd80e41202ed4ee266956d1e1f85598e90ff1904`, whose tree matches merged Main #803. The retained artifact has not been independently unpacked here. This registers only one G5 prerequisite population, with scientific effect NONE and no full G5, CBZ or mathematical award. See [the reviewed design and plan](docs/superpowers/plans/2026-11-10-pytest-bytecode-policy-population.md).

## SDGA Task A compiled-inventory candidate

`tools/sdga/Component.lean` loads exact core-Lean4.34.1 objects, keeps all
ordered OLean parts and compacted regions, observes actual module ownership,
private populations and Meta.isProp, and emits the unchanged Task1 JSONL.
Name identities preserve string/numeric components and UTF-8 bytes. Inventory
axioms use actual missing-fatal type/value/transitive dependency traversal.
TaskB policy qualification and TaskC kernel replay remain incomplete; replay
returns explicit NOT_IMPLEMENTED. Full99-module SDGA execution is later work.

`tools/sdga_component.py` currently contains only two standard-library pure
functions: strict positional deps-json parsing and fixed-local-graph ordering.
Rows contain no filename, so native argv/source custody remains necessary.
Empty pure results do not qualify the fixed nonempty production cohort.

Run the12ordinary pure contracts normally and optimized:

```sh
python3 -B -S tests/test_sdga_component_protocol.py -v
python3 -B -O -S tests/test_sdga_component_protocol.py -v
```

The explicit `tests/sdga_component_contract.py --output <new-external-dir>`
must run normally and optimized with pinnedLean5045d005. It requires6methods
and all39named subcases; missing prerequisites fail. A separately labelled
Python owned-process cleanup preflight earns only resource-cleanup evidence.
The read-only sdga-component workflow runs both suites and retains originals.

Root observed initial implementation absence before authorizing these sources;
fresh native compilation and complete current contracts are required for each
source-specific qualification. Task1
classification/qualification stayBLOCKED, scientific_effectNONE and declared
execution_authenticatedfalse. Mathematical roles, kernel replay, completeIR
coverage and scientific admission remain unresolved. Maintenance owner:none;
stdlib Python and exact pinned core Lean only. Requalify changed inputs.
See the Task2 design, plan, test-repair and source-assumptions reports under
`docs/cbz/` and `docs/superpowers/plans/2026-11-10-sdga-task2-lean-bridge.md`.

Selected native parts currently require Linux x86_64 LE64 ordinary v2. A
source-derived header/root-extent preflight precedes the unchanged native
reader; v2 has no total-length field. Unsupported formats are refused. This
bounded framing check does not certify arbitrary corrupted object graphs,
external dependencies or concurrent host mutation. Original typed C13 refusal
and all six/39 control outcomes remain required on the current source.

## Read-only Pages predecessor observation — 10 November 2026

The temporary read-only workflow retained at `cbz/evidence/pages-predecessor-read-20261110/successful-workflow.yml.txt` records the exact pinned checkout, source identity and `python3 -I -B -S` invocation. Its successful job matched the three public files to the previous observed receipt and compared the prepared ref before/after; the initial import failure is retained separately. The fresh Pages status was empty, so this bounded observation neither authorizes recovery nor proves cancellation. The temporary active workflow was removed; logs and sanitized results are retained alongside the workflow source.

## Pin-aware Layer A composition — G1 component boundary

`tools/cbz/layer_a_federation_scan.py` composes the dynamic root/child graph
from `tools/cbz_drift/crawl.py` with exact-commit Lean blob scanning from
`tools/cbz/layer_a_scan.py`. It requires a published 12-repository vector,
direct sibling clones with matching origin names and exact HEAD commits, a
complete seed-reachable graph, duplicate-key-free strict JSON, and a new
external report destination. Every Gitlink must be represented by a discovered
edge to one vector child at the same object ID. The crawler's BLOCK findings,
missing children, unsupported Git entries, non-UTF-8 Lean blobs, scanner
violations, and selected-source mismatches fail closed. Reports retain the
vector digest, repository commit/tree identities, dynamic graph and per-blob
findings. Exact normal/optimized unit and adverse mutation commands are in
[TOOLING](TOOLING.md#pin-aware-layer-a-source-composition-g1-component).

Qualification is limited to the mechanical topology-to-source-scan
composition. `G1_COMPONENT_ONLY` does not mean G1 PASS: A3 and semantic
mathematical review, full declared-domain reconciliation, the remaining G0 and
G2–G11 work, and one common exact-vector federation run remain open. Reports
explicitly say `semantic_mathematical_review=NOT_PERFORMED`,
`final_g0_g11=NOT_CLAIMED`, and `scientific_effect=NONE`. The tool does not
elaborate Lean, prove a bound, or change a proof disposition.
