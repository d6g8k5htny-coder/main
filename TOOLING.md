# CBZ mission-tool registry

## G11 report field correction — 10 November 2026

The original reports for five independently checked source commits each contain 132 classified `findings` and empty `failing`, `failing_tools` and `skipped` lists. The distinction and original report hashes are retained in [this comparison](cbz/evidence/g11-python-subprocess-options-20261110/g11-findings-correction.json); an empty failing list is not an empty findings list. Counts apply only to the named historical commits.


## Prepared Pages original-byte observer — 10 November 2026

Purpose and scope: verify the exact preserved prepared receipt and its original Pages and metadata ZIPs offline, including source fingerprint and control bytes. With the two original ZIPs (`13728153243.zip` and `13728342519.zip`), `prepared-receipt-original.json`, `verify_prepared_artifact.py` and `check_prepared_verifier.py` copied into an isolated directory named by `CBZ_PAGES_STAGE`, run:

```sh
(cd "$CBZ_PAGES_STAGE" && python3 -B -S verify_prepared_artifact.py prepared-receipt-original.json 13728153243.zip 13728342519.zip)
(cd "$CBZ_PAGES_STAGE" && python3 -B -S check_prepared_verifier.py)
```

The originals are preserved in the separately owned contribution evidence archive; the repository contains the receipt, scripts and recorded outputs. This is an exact-input offline observer, not public readback, a deployment check, a full G0 auditor or the final gate pass. The observer passed on the retained originals and its driver rejected an altered receipt, truncated Pages ZIP, truncated metadata ZIP and changed fingerprint domain in each Python mode.

Recorded source and results: [observer](cbz/evidence/pages-prepared-original-20261110/verify_prepared_artifact.py), [adverse driver](cbz/evidence/pages-prepared-original-20261110/check_prepared_verifier.py), [observed outcomes](cbz/evidence/pages-prepared-original-20261110/prepared-verifier-adverse.json), and [original artifact observation](cbz/evidence/pages-prepared-original-20261110/original-artifacts-observation.json). It is fixed to these exact recorded inputs; it is not a general archive certifier.


## Python subprocess operand validation

Purpose: prevent unsupported or invalid interpreter-option operands in Python subprocess references from manufacturing a static tool-reference credit. The implementation supports only Python `--check-hash-based-pycs` values `default`, `always`, `never`; `-W` values `default`, `error`, `ignore`, `always`, `module`, `once`; and `-X dev`, in separate or supported attached form. Shell options with operands and other values are conservatively uncredited. Supported references are not execution receipts.

```sh
python3 -B -S -m unittest tests.test_g11_census tests.test_g11_workflow_formats
python3 -B -S -O -m unittest tests.test_g11_census tests.test_g11_workflow_formats
python3 -B -S tools/cbz/g11_workflow_formats_mutation_selftest.py
python3 -B -S -O tools/cbz/g11_workflow_formats_mutation_selftest.py
```

Local CPython 3.12.14 executed 287 controls and 22 designated mutations per mode after expanding the positive and negative controls; the earlier source-bound 285-control results remain preserved. The original 328-case self-test also completed per mode; these are scoped local outcomes, not a final G11 certificate. Actual failures and two adapted earlier mutation definitions are preserved in [evidence](cbz/evidence/g11-python-subprocess-options-20261110/).


## G11 bounded interpreter handling

The workflow reference scanner reuses the bounded argument parser and refuses Python or shell interpreter options whose operands are not validated. Version/help, alternate-code and syntax-only controls are tested using actual subprocesses and no-execution markers. The earlier 18-method workflow-format suite and 19-case mutation commands are retained below; the current suite has 24 methods and 22 mutations. A static reference is not an execution receipt; unsupported option forms fail closed.


## G11 workflow-format mutation verification

Purpose: exercise bounded static recognition of direct tool commands behind supported `env` unset options and inside strict JSON job-step run strings, while rejecting unsupported forms and invalid JSON workflow shapes.

```sh
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -m unittest tests.test_g11_workflow_formats
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -O -m unittest tests.test_g11_workflow_formats
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S tools/cbz/g11_workflow_formats_mutation_selftest.py
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -O tools/cbz/g11_workflow_formats_mutation_selftest.py
```

The 22 current mutations require clean selected baselines and authorized selected-body failures; the earlier source-bound 19-case execution and its limits remain recorded in STATUS. The actual old-census failure, red cases and bounded test results are retained under `cbz/evidence/g11-composed-census-20261110/` and `cbz/evidence/g11-workflow-formats-*`. Source references are static evidence, not proof of workflow execution; full JSON workflow semantics, arbitrary shell and dynamic conditions are not certified. JSON no-op and invalid-input findings use line 0 when their exact source line is unavailable.

## G11 assertion-origin mutation verification

Purpose: test that the G11 mutation grader credits only the designated test body's actual assertion or its explicitly enumerated unittest oracle, using live pre-cleanup traceback code identities. Historical filename-filtered totals remain observations with an origin-attribution limitation; see [the adverse run](cbz/evidence/g11-origin-adverse-20261110/).

```sh
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -m unittest tests.test_g11_origin_provenance
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -O -m unittest tests.test_g11_origin_provenance
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S tools/cbz/g11_origin_mutation_selftest.py
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -O tools/cbz/g11_origin_mutation_selftest.py
```

The earlier five bounded guard mutations each required a clean selected baseline and an actual authorized selected-body failure; the current seven-case source is recorded in STATUS. Local 3.12.14 results, prior adverse failures and supported-domain limits are in [the local evidence](cbz/evidence/g11-origin-selftest-local-20261110/). The existing census and original 328 mutations remain separate, and this tool does not certify arbitrary hostile code or the final G11 gate.

## SDGA Task A integration — 10 November 2026

Main #797 integrated the bounded compiled-object inventory and custody controls at `b6be588c82d2256c917b7d26d901085bc90319fb`. The later dated STATUS entry records its source-bound hosted execution, exact normal and optimized commands and limits. The earlier candidate description below is historical. Classification and qualification remain BLOCKED, replay is NOT_IMPLEMENTED, and this tool does not establish scientific acceptance or a final federation gate.


## Empty Pages status adverse control — 10 November 2026

Purpose: refuse the observed empty deployment status without changing the receipt, and detect a mutant that would treat it as canceled. The recovery tool remains limited to its explicit authenticated cancellation contract. Source, local controls, origin records, actual outputs and their boundaries are in `cbz/evidence/empty-pages-status-adverse-20261110/`. Python 3.12.14 ran 34 controls and 38 clean-baseline/selected-oracle mutation pairs per mode, with three unauthorized origins rejected per mode. Fresh hosted checks are required; this is not a live recovery or final G0. Run:

```sh
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
python3 -B -O -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
CBZ_SITE_NORMAL=$(mktemp -d)/mutations
CBZ_SITE_OPTIMIZED=$(mktemp -d)/mutations
env -u PYTHONPATH -u PYTHONHOME -u PYTHONPYCACHEPREFIX -u PYTHONSTARTUP -u PYTHONUSERBASE python3 -B -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_NORMAL"
python3 -B -O -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_OPTIMIZED"
```


## Normal Pages publisher atomic-head controls — 10 November 2026

`tools/current_site_publication.py` verifies immutable receipt objects and,
after Main #802, advances the fixed receipt ref through GitHub GraphQL
`updateRefs` with the exact expected old commit and `force: false`. It
rejects direct REST ref patches and retains bounded readback and unknown-outcome
handling. The recovery wrapper uses the same publication interface while
maintaining its own checks. This scope does not authenticate future GitHub
responses or establish public deployment.

From Main, run:

```sh
python3 -B -S -m unittest -v tests.test_current_site_publication
python3 -B -O -S -m unittest -v tests.test_current_site_publication
CBZ_PUBLISH_NORMAL=$(mktemp -d)/mutations
CBZ_PUBLISH_OPTIMIZED=$(mktemp -d)/mutations
python3 -B -S tools/cbz_site_publisher_cas_mutations.py --output "$CBZ_PUBLISH_NORMAL"
python3 -B -O -S tools/cbz_site_publisher_cas_mutations.py --output "$CBZ_PUBLISH_OPTIMIZED"
```

Hosted tested merge `d243e1a2c833e5039b9cd0d1ceb9aa5682c78e35` ran 40
tests without skips per mode, 11 designated mutation pairs per mode, and
rejected three unauthorized assertion origins and one runtime error per mode.
The tracer is scoped to trusted synchronous unittest. The corresponding
artifact's reported digest and the full job log are identified in STATUS;
its ZIP was not independently unpacked here. The later recomposed artifact
`13734195859` was independently read back in job `129618998455`: digest,
CRCs, tested-source hashes, unit results and selected mutation origins were
checked in both modes. The accompanying recovery archive `13733836323` was
also checked. These are scoped component observations, not final G0.
Earlier real red and candidate failure logs are retained. This is not a full auditor, final G0 or proof.

## Guarded Pages receipt recovery — 10 November 2026

`tools/cbz_site_receipt_recovery.py` narrowly reconciles a canceled prepared
receipt to its preceding observed candidate, preserving the failed head in
ancestry. It requires exact caller-supplied heads, matching prior receipt
ancestry, no missing failed-candidate snapshots, live public bytes, a matching
completed failed run, authenticated `deployment_cancelled` status and the
current Main source. It rereads the guards around two appends and uses GitHub
`updateRefs` with the exact expected head and `force: false` for each; a
failed write readback leaves the resulting ref state uncertain until inspected.
It runs only through an
explicit Main-branch `workflow_dispatch` in `.github/workflows/cbz-site-recovery.yml`.
The workflow's PR controls are read-only and the dispatch shares the normal
publication concurrency group. See [STATUS](STATUS.md#guarded-pages-receipt-recovery--observed-10-november-2026)
for exact guarded dispatch and its staleable input values.

Run from Main:

```sh
python3 -B -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
python3 -B -O -S -m unittest -v tests.test_cbz_site_recovery.SiteRecoveryTests tests.test_cbz_site_recovery_workflow.RecoveryWorkflowTests
CBZ_SITE_NORMAL=$(mktemp -d)/mutations
CBZ_SITE_OPTIMIZED=$(mktemp -d)/mutations
python3 -B -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_NORMAL"
python3 -B -O -S tools/cbz_site_recovery_mutations.py --output "$CBZ_SITE_OPTIMIZED"
```

The repaired local control block observed 34 tests without skips per mode, 27 source
and 10 workflow mutations with clean baselines and designated assertion
failures per mode, and three subject/helper/lifecycle-origin refusals per mode.
Its existing traceback recorder is scoped to trusted synchronous unittest.
The original 28-test/28-mutation campaign missed a rollback race; its adverse
test and the earlier failed fixture and mutation runs remain in contribution evidence.
The normal publisher's REST ref update at Main `31bc4c1f` lacked this
atomic expected-head guarantee; the later candidate above has separate checks.
These checks do not prove an authenticated Pages status is available or that a
real dispatch succeeded; reads and external actor state are not atomic. They
are not a full tool audit, final G0 or mathematical certification.

## Selected historical text custody readback — 10 November 2026

**Purpose and scope.** Independently replay captured Git tree comparisons,
reselect the stated suffixes, and read the selected blob packs by Git SHA-1
and SHA-256. Git and Python's standard library are required.

This candidate preserves exact Git head/tree objects and selected changed
head-side text blobs from 430 historical public Main and Math refs: 588 Main
`.lean` blobs and 608 Math `.lean`/`.md` blobs, with 6,867 head/path bindings.
The case-sensitive suffix selection, separately observed defaults, exact
identities and exclusions are in the [custody record](cbz/evidence/public-selected-text-custody-20261110/README.md). It does not
preserve deleted default-side blobs, unchanged files, other suffixes, Gitlink
contents or private refs. Ref currency, semantic uniqueness, proof status,
logical isolation and scientific acceptance are not inferred. No ref is
removed.

**Exact command.** From a Main checkout:

```sh
CBZ_TEXT_CHECK_DIR=$(mktemp -d) || exit 1
cp -a cbz/evidence/public-selected-text-custody-20261110 "$CBZ_TEXT_CHECK_DIR/text-custody" || exit 1
cd "$CBZ_TEXT_CHECK_DIR/text-custody" || exit 1
sha256sum -c SHA256SUMS || exit 1
python3 -B -S cold_restore_captured_text_blobs.py main || exit 1
python3 -B -S cold_restore_captured_text_blobs.py Math- || exit 1
python3 -B -S test_captured_text_blobs_adverse.py || exit 1
```

**Observed verification and limits.**

A fresh copy of the packaged record checked all 24 checksums, completed four
Main/Math cold readbacks in normal and optimized Python modes, and ran the
specified adverse driver: two clean passes, 30 altered-selection or source
record rejections, four detected verifier-mutant executions and two damaged-pack
rejections. These are bounded source-custody controls, not a complete Layer A
auditor, proof inventory or final G0/G10 gate.

## Public branch custody readbacks — 10 November 2026

**Purpose and scope.** Compare captured public head tree/path identities to a
separately observed default and verify only the selected head-side blob packs.
The exact records and exclusions are in the [custody record](cbz/evidence/public-branch-custody-20261110/README.md).
The scripts use Python standard library and Git in a disposable copy.

**Exact command.** From the Main checkout:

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

**Observed verification and limits.**

A fresh temporary-copy run checked all 62 packaged checksums, restored the
six-repository tree and selected-blob packs in both Python modes (24 passes),
and ran the four specified adverse drivers. Each Workspace and query pair
observed six clean controls, 28 malformed-report/manifest rejections, four
detected verifier-mutant executions and four damaged-pack rejections. These
bounded controls are not a full auditor, final G0/G10 or scientific review.
This candidate preserves selected public Git objects from 58 captured refs in
seven repositories, including 301 distinct head-side blobs counted per
repository. The source/default reads were separate and historical; Workspace
head `d486c55d` has since merged. The packages do not preserve deleted
default-side blobs, all unchanged branch files or Gitlink target contents.
Object and path differences do not establish unique work, proof or quarantine
disposition, ownership, logical isolation or permission to delete a ref. No
branch or tag is removed. The complete scoped identities, original outcomes and
limits are in the [custody record](cbz/evidence/public-branch-custody-20261110/README.md).
The verifier makes no assertion about private repositories, all branch blobs,
semantic content, mathematical correctness or current default-tip currency.

## Historical tag custody verifiers — 10 November 2026

**Purpose and scope.** The two readback scripts under
`cbz/evidence/tag-custody-20261110/` check two supplied historical archives
against seven fixed observed tag objects/commits, Git tree paths, source bytes
and modes. Their common helper handles explicit failures in normal and
optimized Python. They are bounded source-custody verifiers, not a complete
diff enumerator, theorem or quarantine classifier, or federation auditor.

**Commands.** From Main, retain each output and exit:

```sh
(cd cbz/evidence/tag-custody-20261110 && sha256sum -c SHA256SUMS)
python3 -B -S cbz/evidence/tag-custody-20261110/verify_math_tag_native_custody.py cbz/evidence/tag-custody-20261110/math-tag-native-custody-20261110.tar.gz
python3 -B -O -S cbz/evidence/tag-custody-20261110/verify_math_tag_native_custody.py cbz/evidence/tag-custody-20261110/math-tag-native-custody-20261110.tar.gz
python3 -B -S cbz/evidence/tag-custody-20261110/verify_main_tag_native_custody.py cbz/evidence/tag-custody-20261110/main-tag-native-custody-20261110.tar.gz
python3 -B -O -S cbz/evidence/tag-custody-20261110/verify_main_tag_native_custody.py cbz/evidence/tag-custody-20261110/main-tag-native-custody-20261110.tar.gz
CBZ_TAG_TEST_DIR=$(mktemp -d) || exit 1
cp cbz/evidence/tag-custody-20261110/* "$CBZ_TAG_TEST_DIR/" || exit 1
python3 -B -S "$CBZ_TAG_TEST_DIR/test_tag_custody_adverse.py" after-repair || exit 1
python3 -B -S "$CBZ_TAG_TEST_DIR/test_tag_custody_code_mutations.py" || exit 1
```

**Verification and limits.** The first verifier versions accepted corrupted
source under `-O` and some duplicate or relabeled binding records. The record
retains those scripts, corrupted inputs and actual outputs. The repaired input
campaign observed four clean controls and 28 rejected altered inputs across
both modes. Two designated helper-code mutations were caught for both archives
in both modes (eight executions). The exact documented commands were rerun
from a fresh temporary copy. These specified tests do not prove exhaustive
verifier soundness, mathematical claims, logical isolation or final G0.
The [custody record](cbz/evidence/tag-custody-20261110/README.md) states the
observed source identities and original authorship boundaries.

## Foundation archive custody

**Purpose and scope.** Preserve the exact unmerged #695 catalog and the three
named cusp source trees. This is byte custody, not a proof or quarantine
admission tool. The compressed catalog expands to Git blob
`892466e68f90a584e214f60c86c7c493d4f9c42e`; the source archive has 87 files
across 72 original Git blobs. Original review and failure records remain data.

**Commands.** From the Main checkout:

```sh
sha256sum -c cbz/evidence/foundation-custody-20261110/SHA256SUMS
gzip -cd cbz/evidence/foundation-custody-20261110/catalog.json.gz | git hash-object --stdin
tar -tzf cbz/evidence/foundation-custody-20261110/archive-sources.tar.gz
```

**Verification and limits.** The original tag targets, tree entries, archive
bytes, Git and SHA-256 identities were independently compared; the captured
readback and the first failed source fetch are in the
[custody record](cbz/evidence/foundation-custody-20261110/README.md). A hash
match does not authenticate semantic claims, axiom safety, isolation or
scientific review. The historical comparison's one-off scripts retain their
original scratch paths and are not an admitted gate or a portable verifier.

## Auditor origin controls

**Purpose and scope.** `tests/cbz_auditor_origin.py` adapts the existing
`tests/cbz_inventory_origin.py` pre-cleanup recorder for the Lean lexical and
Python A3 census mutation suites. It admits only selected synchronous test
bodies and the recorder's finite standard-unittest oracle set; it is not a
hostile-child sandbox, a mathematical proof or a complete federation auditor.
For each selected mutant it records unchanged subject-byte hashes and requires
a clean selected baseline. The two historical full-suite baselines explicitly
check and retain their two and four inner recursion-guard skips, respectively.

**Commands.** From a clean Main checkout, with new evidence directories outside
the checkout (omit either variable only when retained child evidence is not
needed), run each group in normal and optimized mode:

```sh
mkdir /absolute/new-census-evidence /absolute/new-adapter-evidence
CBZ_AUDITOR_ORIGIN_MUTATION_EVIDENCE_DIR=/absolute/new-adapter-evidence python3 -B -S -m unittest tests.test_cbz_auditor_origin tests.test_cbz_inventory_origin tests.test_cbz_auditor_origin_mutations tests.test_cbz_auditor_origin_workflow -v
CBZ_AUDITOR_EVIDENCE_DIR=/absolute/new-census-evidence python3 -B -S -m unittest tests.test_cbz_layer_a_scan tests.test_cbz_auditor_hardening tests.test_cbz_layer_a_scan_mutants tests.test_cbz_a3_float_census -v
# Repeat both commands with -O and separate new evidence directories.
```

**Verification.** The preserved pre-repair real subject-origin failures are
[here](cbz/evidence/auditor-origin-20261109/README.md). The added controls
exercise clean subjects, actual selected-body failures, direct and nested
subject failures, changed source, missing provenance, forged text and
failed evidence writes. Five adapter source mutations have designated
clean-baseline and actual-failure controls; the two existing source campaigns
contain 75 Lean and 27 A3 mutations. The dedicated workflow preserves original
child reports and source snapshots in both modes. Its actual shell guards are
also exercised with synthetic child outcomes and seven guard-removal controls. Actual exact-head hosted
execution and independent readback are required before qualification; historical
pilot observations do not establish final G0, G1 or scientific acceptance.

The Lean scanner also treats a `skipKernelTC` component with a following dotted
member as an A2 signal, including escaped components. This is conservative
spelling detection, not alias resolution or a determination that a setting was
enabled. Two actual negative fixtures exposed the earlier miss; the original
and repaired outcomes are preserved in
[the evidence record](cbz/evidence/lean-option-member-20261110/README.md).


**State: component registry; the final federation toolchain is incomplete.**

This file lists runnable mission-relevant tools present in Main. The latest
observed integration boundary is recorded below; older source-parent bindings
are preserved in their dated sections as history. Each entry states purpose,
command, verification and scope. A component passing in isolation does not
complete a CBZ gate or the final G0–G11 matrix.

## Pinned #525 graph-binding composition

**Purpose and scope.** Exercise the historical Main #525 binding contract
with its declared Math commit available. It checks the recorded graph and
binding classifications; it does not establish continuum proofs, scientific
acceptance, full regression or final G7. The navigation workflow preserves
the original discovery, then requires the selected test's actual normal
result and runs it separately with optimization; missing sources, skips and
failures are errors. Its shell controls assume a trusted unittest producer,
not a hostile-process sandbox.

**Commands.** From a Main checkout whose Git history contains
`29b7d5969e2cd707debb7449c69a71bbcd39cf63`, with `CBZ_MATH_REPO` naming a
new path outside that checkout:

```sh
git init --bare "$CBZ_MATH_REPO"
git -C "$CBZ_MATH_REPO" fetch --no-tags --no-write-fetch-head --depth=1 https://github.com/d6g8k5htny-coder/Math-.git dbe6c0a1b1a22c7404b0fd173ee0043b98a08cde
git -C "$CBZ_MATH_REPO" cat-file -e 'dbe6c0a1b1a22c7404b0fd173ee0043b98a08cde^{commit}'
git cat-file -e '29b7d5969e2cd707debb7449c69a71bbcd39cf63^{commit}'
GB_MATH_CHECKOUT="$CBZ_MATH_REPO" python3 -B -S -m unittest -v tests.test_graph_binding_check.Composition525Test
GB_MATH_CHECKOUT="$CBZ_MATH_REPO" python3 -B -O -S -m unittest -v tests.test_graph_binding_check.Composition525Test
python3 -B -S -m unittest -v tests.test_navigation_graph525 tests.test_navigation_workflow tests.test_navigation_history tests.test_navigation_discovery
python3 -B -O -S -m unittest -v tests.test_navigation_graph525 tests.test_navigation_workflow tests.test_navigation_history tests.test_navigation_discovery
```

**Verification.** The local real-block replay used the fetched pinned Math
tree `acaf4fd05dc4392900d24fd58e13347009187317`; 37 normal binding tests
and the selected optimized test passed without skips. The 33 focused
workflow controls passed in each mode. They include eight actual changes to
the shell guard executed against synthetic subprocess results, each showing
that removing a guard reopens its corresponding refusal. These are not
hosted or whole-federation qualification; preserve the failed earlier
wrong-working-directory replay and inspect fresh hosted artifacts.

## Workspace vector and pin checks — 9 November 2026

**Purpose.** Workspace `tools/verify_federation_vector.py` checks a selected
twelve-repository immutable source cut, its eight Workspace pointers, four
canonical bindings and nine lock packages. `tools/verify_pins.py --require-current`
separately compares the eight public pins with observed
remote defaults. `tools/verify_canonical_inputs.py` checks the four selected
canonical source blobs. None proves mathematical statements or an atomic
federation state.

**Commands.** From a clean Workspace checkout, run:

```sh
python3 -B -S -m unittest discover -s tests -p 'test_verify_federation_vector*.py' -v
python3 -B -O -S -m unittest discover -s tests -p 'test_verify_federation_vector*.py' -v
python3 -B -S tools/verify_federation_vector.py --root /absolute/siblings --vector /outside/vector.json --output /outside/new-offline.json
python3 -B -S tools/verify_federation_vector.py --root /absolute/siblings --vector /outside/vector.json --network --output /outside/new-network.json
python3 -B -S tools/verify_pins.py --require-current
python3 -B -S tools/verify_canonical_inputs.py
```

**Verification and scope.** Workspace #60's exact tested merge ran 254 tests
per mode without skips and 13 actual source mutants with clean baselines per
mode. Its adverse spoofed-path subject is refused, and removing the new guard
reopens the false kill in both child modes. The grader uses live pre-cleanup
code identities and supports selected synchronous unittest bodies and standard
unittest helpers, not arbitrary helpers or hostile runtime code. Earlier
filename-based results remain historical. The later offline and earlier
network observations and their exact boundaries are recorded in STATUS;
full tracked working parity and Git hygiene were not assessed.

## Later provenance and prepared Node tools — 9 November 2026

**Inventory and freshness mutation provenance.** The respective tools are
`tests/cbz_inventory_origin.py` and
`cbz/evidence/node-status-freshness/run_mutations.py`. Their purpose is to
record actual pre-cleanup traceback provenance and refuse subject, callback,
lifecycle, runtime and malformed-result failures as oracle kills. Main
`1902aac1` wrongly admitted a distinct code object equal to an authorized
stdlib oracle in both tools; the freshness runner also accepted a selected
body called from setup or teardown and a relabeled runtime error. See the
later STATUS observation. The candidate compares live code objects by
identity, tracks execution phase and requires an actual AssertionError.
Inventory additionally refuses a
skipped selected target and restores the exact status-isolation failure/count.
The distinct Math identity-origin defect and draft correction are recorded in
STATUS; the three affected Math graders require their own fresh qualification.
Finite standard unittest callable-raise, mock-call, log and warning assertion
forms have explicit controls. Arbitrary test-class helper methods are not
authorized by this tool, including helpers that assert; such failures are
refused. Neither tool is a hostile
code sandbox or a general proof of mutation quality.

From a clean Main checkout, run the component controls and experiments:

```sh
python3 -B -S -m unittest tests.test_cbz_inventory_origin -v
python3 -B -O -S -m unittest tests.test_cbz_inventory_origin -v
python3 -B -S -m unittest discover -s tests -p test_cbz_inventory.py -v
python3 -B -O -S -m unittest discover -s tests -p test_cbz_inventory.py -v
python3 -B -S -m unittest tests.test_node_status_mutation_grader -v
python3 -B -O -S -m unittest tests.test_node_status_mutation_grader -v
python3 -B -S cbz/evidence/inventory-origin-20261109/run_self_mutations.py
python3 -B -O -S cbz/evidence/inventory-origin-20261109/run_self_mutations.py
python3 -B -S cbz/evidence/inventory-origin-20261109/run_driver_adverse.py
python3 -B -O -S cbz/evidence/inventory-origin-20261109/run_driver_adverse.py
python3 -B -S cbz/evidence/node-status-freshness/run_mutations.py
python3 -B -O -S cbz/evidence/node-status-freshness/run_mutations.py
```

**Reference-crawler mutation grader.** `tools/cbz/reference_crawler_mutation_check.py`
uses the frozen crawler test population and designated source mutations.
At Main `1902aac1` it accepted spoofed unittest filenames, did not propagate
optimized mode to its child, and accepted skipped and expected-failure cases.
Historical v2 failmaps and their observed counts remain retained with those
limits. This candidate uses pre-cleanup code identities, exact selected test
population and modes, fails closed on skips/expected failures, and writes v3
failmaps bound to the crawler and grader bytes, Python version and optimization
mode; it does not promote old v2 evidence. It rejects recorded errors,
duplicate failures and inconsistent selected-frame provenance. Local
CPython 3.12.14 grader controls ran 23 tests with 16 grader-source mutations
per parent mode without skips. The full 109-mutant campaign and hosted
execution remain necessary before qualification. Serialized failmap
fields alone do not authenticate an untrusted producer. It is not a hostile
runtime sandbox or final G0/G6.

```sh
python3 -B -S -m unittest tests.test_reference_crawler_mutation_check -v
python3 -B -O -S -m unittest tests.test_reference_crawler_mutation_check -v
python3 -B -S tools/cbz/reference_crawler_mutation_check.py --write-failmap "$CBZ_EVIDENCE/crawler-normal-v3.json"
python3 -B -O -S tools/cbz/reference_crawler_mutation_check.py --write-failmap "$CBZ_EVIDENCE/crawler-optimized-v3.json"
```

**Prepared Node regression.** `tools/cbz_node_regression.py` prepares bounded,
source-bound historical fixtures, runs every tracked Node test, checks the
source/fixture endpoints and records real TAP and result data. At tested Main
#784 its hosted job ran 33 admitted helper controls and 767 Node cases per
Python preparation mode, with zero failures/skips/cancellations/todo and 39
fixture files per mode. The earlier 766/767 failure stays historical. The
unadmitted mutation/control launcher was not run. Exact prerequisites and
commands for both modes are in [STATUS.md](STATUS.md#later-node-inventory-and-pin-observations--9-november-2026)
and the [cold-start guide](docs/cbz/COLD_START.md#prepared-node-regression).
The checks do not cover changes restored between endpoints, hostile runtimes,
untracked dependencies, the whole federation or scientific alignment.

## Inventory mutation-origin recorder — 9 November 2026

**Purpose and scope:** `tests/cbz_inventory_origin.py` records live traceback
code identities for the explicitly selected synchronous unittest bodies in
the inventory mutation controllers. Subject, helper, nested callback,
lifecycle, unexpected skip, runtime and malformed-result failures are refused.
The full-suite path admits only four named recursion-controller skips. It is
not a hostile-code sandbox, a proof checker, or a federation-wide auditor.

**Commands** from a Main checkout:

```sh
python3 -B -S -m unittest discover -s tests -p test_cbz_inventory.py -v
python3 -B -O -S -m unittest discover -s tests -p test_cbz_inventory.py -v
python3 -B -S -m unittest discover -s tests -p test_cbz_inventory_origin.py -v
python3 -B -O -S -m unittest discover -s tests -p test_cbz_inventory_origin.py -v
python3 -B -S cbz/evidence/inventory-origin-20261109/run_self_mutations.py
python3 -B -S cbz/evidence/inventory-origin-20261109/run_driver_adverse.py
```

**Observed verification:** 83 contract tests passed per mode without
top-level skips; twelve source mutants were killed per mode after eleven
original-source baselines. A subject-contaminated full-suite child was refused
in each mode, with 83 failures and the four declared skips retained. Four
recorder mutants were killed per child mode using the separately qualified
node-freshness origin checker. The driver-adverse check refused a no-op and a
subject assertion in both parent modes; both stop at the first normal child.
The initial missed post-status and target mutations and a driver parsing error
are retained. Exact source hashes, logs and scope are in
[the inventory guide](docs/cbz/INVENTORY_RECOVERY.md#inventory-assertion-origin-repair--9-november-2026).

## Observed freshness tool integration — 9 November 2026

The node-status provenance guard below landed through Main #782. Workspace
#55 later refreshed the Main pin; its sequential observation is in STATUS.
Current-head
hosted controls job `129353108258` exercised 20 focused controls, eight
designated guard detections and 22/22 authorized original-mutation kills per
parent mode, including real subject-origin refusals in both child modes. Its
commands, original false kill and bounded synchronous-unittest scope remain
documented below; historical outcomes are not rebound. See
[STATUS.md](STATUS.md#observed-integration-boundary--9-november-2026) for
the source boundary, current stale record, retained failures and final-gate
limits. This section supersedes earlier dated current-tip descriptions.

## T10 structural readback probe — 9 November 2026

**Purpose and scope:** a one-off, non-admitted evidence probe checks that
the eleven named fields exist with basic nonempty types in the retained T10
proposals, that owner is `none`, maintenance is `zero`, and ids are unique.
It does not evaluate truth, mathematical blocking reasons, exact boundaries,
logical isolation, scientific review or adoption. The source and reports are
in separately read-back Library file
`libfile_fde3_f-765237bb3abc8191a41b33747a6fc852_59a0f9f234e48191bc19fddcc0f80648`,
SHA-256 `fb4d20e9a6e653e589e3e93cf053026ba73aa290367aba9309cecb5958ed6bcb`.
Its input `records_verified_t10.json`, SHA-256
`2ee2f0e5d9784cfee824450efb7f8c35f9f89f2dc1199451b913122613b28722`, is in
the retained T10 readback supplement named in STATUS.

**Commands:** after extracting those two retained artifacts into the same
working directory and supplying a new output path:

```sh
python3 -I -B check_fields.py records_verified_t10.json t10-fields-normal.json
python3 -I -B -O check_fields.py records_verified_t10.json t10-fields-optimized.json
cmp t10-fields-normal.json t10-fields-optimized.json
```

**Observed verification:** 65 records had no structural errors; the probe
refused 26 missing, null, invalid-value or duplicate-id controls in each mode,
and both reports were byte-identical. Its literal review-word matches are
flags for interpretation, not semantic judgments. This is not a federation
auditor, a source-mutation qualification or a final gate.

## Landed inventory classifier boundary — 9 November 2026

Main #780 landed as `b1d36c80403acc96d257b9e71140a6cb83a595af` with its
tracked-source inventory CLI and its documented bounded scope. At its observed
head `24ad8a143862fb9255fc6e2e7bf08c12f989f71d`, an isolated A8 probe
showed that subject-origin assertions could satisfy its mutation-result
conditions, including the full-suite inventory conditions. This does not
change or refute the earlier historical mutant runs. Future mutation counts
need actual pre-cleanup traceback/code provenance and explicitly authorized
test or oracle origins, plus fresh adverse checks. Exact observations and
source-bound evidence are in [STATUS.md](STATUS.md#observed-integration-boundary--9-november-2026)
and DECISIONS. The inventory source is present; its mutation classifiers are
not admitted as sound and provide no final G0 or G6 qualification.

## Node-status freshness origin guard candidate — 9 November 2026

**Purpose:** reject false mutation kills caused by failures in the subject,
helpers, nested callbacks or test lifecycle. The original eleven designated
mutations remain; the runner captures pre-cleanup unittest traceback code
identity, test identity, outcome and counts for each actual child execution.

**Commands:** from this Main candidate checkout:

```sh
python3 -B -S -m unittest tests.test_node_status_mutation_grader -v
python3 -B -O -S -m unittest tests.test_node_status_mutation_grader -v
python3 -B -S cbz/evidence/node-status-freshness/run_mutations.py
python3 -B -O -S cbz/evidence/node-status-freshness/run_mutations.py
```

**Verification:** the local CPython 3.12.14 focused suites passed 20/20 in
each parent mode. They exercise both child modes, a real subject-origin
adverse replacement, malformed counts and reports, failure/skip combinations,
workflow bypass attempts, and four designated grader-guard mutations. The
extracted workflow block exited zero: 22/22 authorized original-mutation
kills and eight authorized grader-guard detections were recorded per parent
mode, each covering both child modes. Hosted current-site job `129350315907`
also passed, and artifact `13700485135` independently exposed the same
20-control, eight-guard and 22-kill counts per parent mode with both real
subject-origin refusals. These apply to tested merge `0f76c40f…` only;
later candidate heads require fresh checks. The previous false-kill and strict freshness
observation are retained separately as identified in
[STATUS.md](STATUS.md#freshness-provenance-repair-candidate--9-november-2026).

**Scope:** selected synchronous unittest cases and the named mutation and
oracle patterns. It is not a general mutation framework, a hostile-process
sandbox, a mathematical verifier or the final federation G0–G11 pass. The
workflow attempts to retain produced stdout, stderr and JSON on failure.
The strictly read-only freshness command is `python3 -B -S tools/node_status_refresh.py
records/node_status --check`; an observed stale record makes it exit nonzero.

## Navigation history guard candidate — 9 November 2026

Purpose: ensure the existing history-backed reader-source checks actually run
without skips in the navigation workflow. The workflow requests a full Git
checkout, records `navigation-evidence/history-reader.log`, requires a
positive final test count and clean final `OK`, and requires five named
source-identity tests. A missing suite, child error, skip or incomplete result
fails the step; the original full discovery and failure artifact are retained.

From a Main checkout containing the candidate, run:

```sh
python3 -B -S -m unittest -v tests.test_navigation_history tests.test_navigation_discovery tests.test_navigation_workflow
python3 -B -S -O -m unittest -v tests.test_navigation_history tests.test_navigation_discovery tests.test_navigation_workflow
python3 -B -S -m unittest -v tests.test_reader_links.FiniteH0LifetimeReading tests.test_reader_links.UniversalitySourcesReading
```

Local observations: 25/25 focused controls per mode; the actual full-history
selected suite ran 20/20 without skips, while a depth-one checkout produced
twelve skips and the exact shell block rejected it. Nine synthetic workflow
mutations were killed per mode with captured test-body assertion provenance;
four origin controls excluded helper, nested callback and subject failures.
The bounded probe source, commands, logs and limits are retained in the
qualification archive identified in
[STATUS.md](STATUS.md#navigation-history-candidate--9-november-2026). It is
not a general mutation grader. Hosted execution was not observed when this
record was made; inspect the actual current-head checks. This is a
source-identity engineering control, not a proof, scientific review, full
regression, final G5 or G11 admission.

## Current integrated v139 tool binding — 9 November 2026

The bounded G11 commands below were actually observed at signed Main
`ed5d83b7eff354cd7025117f4d2371422acd816b`, tree
`87fdabafadfdb1ee2b766222b6d0c313de8d9a89`, which signed Workspace
`7019083126d3e9fb732447dee5c2895d8c5b7475` pins exactly:

```sh
python3 -B -S -m unittest tests.test_g11_census
python3 -B -S -O -m unittest tests.test_g11_census
python3 -B -S tools/cbz/g11_mutation_selftest.py --json
python3 -B -S -O tools/cbz/g11_mutation_selftest.py --json
python3 tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
python3 -B -S -m unittest discover -s tests
python3 -B -S -O -m unittest discover -s tests
```

The first two commands pass 263/263 controls per mode; the mutation self-tests
kill 328/328 designated mutants per mode. The censuses pass with 69 tools,
zero unresolved tools and zero production findings and are byte-identical at
SHA-256 `a11ec958365f7eb2fa4fd35672398d866e051d08a0d62b88692f7d10b5dbec56`.
Complete discovery passes 2,459 tests per mode with 25 explicit skips. These
are author-observed component results, not independent review, a 100% full
regression, the final federation G11 gate or a same-snapshot G0--G11 run.

All exact-head Main jobs passed. The landed workspace workflow
`42581324023` failed on attempt 1 when the pinned Elan archive returned HTTP
504 after source controls passed; the failed output is preserved. A targeted
retry on the same signed commit succeeded on attempt 2, including the formal,
architecture, landing and verification jobs. The retry verifies recovery; it
does not rewrite the failed attempt. Durable v139 identities, scope and gate
limits are registered in
[STATUS.md](STATUS.md#current-integrated-v139-binding--9-november-2026).

## Current G11 tool-surface closure — 9 November 2026

This candidate starts from signed Main
`848cd66bbf4a73e77a6f3e1fff64ce4796150f6d`. The registered commands are:

```sh
python3 -B -S -m unittest tests.test_g11_census
python3 -B -S -O -m unittest tests.test_g11_census
python3 -B -S tools/cbz/g11_mutation_selftest.py --json
python3 -B -S -O tools/cbz/g11_mutation_selftest.py --json
python3 tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
python3 -B -S -m unittest discover -s tests
python3 -B -S -O -m unittest discover -s tests
```

At exact deletion commit `26bd26594c6bf7d1678ae0ea40483b61e07fac61`,
the first two commands pass 263/263 controls per mode and the mutation
self-tests kill 328/328 designated mutants per mode. Both mutation receipts
are byte-identical at SHA-256
`e73ecb9f1a31208d4a92dfc5359e11ea8c6de833ab0df1495cc3c5675f05b97e`.
Both censuses pass with 69 tools, zero unresolved tools and zero production
findings and are byte-identical at SHA-256
`793a7f09cdafb40b22283d284722a495628c22b707631ae0e887b10fb123adc6`.
Both complete discoveries run 2,459 tests with exit 0 and 25 explicit skips.

The thirteen removed drivers and their exact native recovery identities are
registered in [STATUS.md](STATUS.md#current-g11-tool-surface-closure-candidate--9-november-2026).
The G11 component is closed only for this exact candidate tree. These commands
do not run the final federation matrix, Lean/kernel/axiom gates or a STATUS-only
cold start, and the skipped tests prevent full-regression-100% credit.

## Current Atlas unexercised-driver consolidation — 9 November 2026

This candidate starts from signed Main
`31150f4a0736cb79bf33e366b6b725b061126000`. The registered verification
commands are:

```sh
python3 -B -S -m unittest tests.test_g11_census -v
python3 -B -S -O -m unittest tests.test_g11_census -v
python3 -B -S tools/cbz/g11_mutation_selftest.py --json
python3 -B -S -O tools/cbz/g11_mutation_selftest.py --json
python3 -B -S tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -B -S -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
python3 -B -m unittest discover -s tests -v
python3 -B -O -m unittest discover -s tests -v
```

At exact deletion commit `98dfecca599aa05b2007ec41d72fd605dd13f99e`,
the first two commands pass 263/263 controls per mode; the next two kill all
328 designated mutants per mode and produce byte-identical receipts at
SHA-256 `e73ecb9f1a31208d4a92dfc5359e11ea8c6de833ab0df1495cc3c5675f05b97e`.
The censuses are byte-identical at SHA-256
`5a59528f3db330596c0b7df13d0bb03a95e2971183a1a008547cf42e09a2da80`,
contain zero production findings, retain 82 current tools and 13 unresolved
tools, and exit 1. Complete discovery runs 2,459 tests per mode and preserves
two managed Chromium socket errors plus 23 skips. G11 and full regression
remain FAIL.

The eight removed drivers and their exact native blob/size/SHA-256 recovery
identities are registered in
[STATUS.md](STATUS.md#current-g11-atlas-driver-consolidation-candidate--9-november-2026).
Their historical documentation and evidence remain; removal is maintenance
reduction, not runtime, accessibility, mathematical, scientific or G11
acceptance. No command here is the final federation G0--G11 orchestrator.

## Current unreferenced-driver retirement — 9 November 2026

This candidate starts from Main
`7712277ced9170c8d61d8f324319f40177c145b1`. The registered verification
commands are:

```sh
python3 -B -S -m unittest tests.test_g11_census tests.test_g11_current_architecture_references tests.test_g11_current_atlas_formal_bridge_reference
python3 -B -S -O -m unittest tests.test_g11_census tests.test_g11_current_architecture_references tests.test_g11_current_atlas_formal_bridge_reference
python3 -B -S tools/cbz/g11_mutation_selftest.py
python3 -B -S -O tools/cbz/g11_mutation_selftest.py
python3 -B -S tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -B -S -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
python3 -B -m unittest discover -s tests -v
python3 -B -O -m unittest discover -s tests -v
```

At exact deletion commit `0a36115eefd1d4d26dd575e720e6e9ded172999a`,
both reports are byte-identical at SHA-256
`67a6c46c4752b1a9276502dd6ebfe8c9e127a38adefc5c3f7b8da64a5d1312c5`,
have zero production findings, retain 21 tools and exit 1. The first four
commands pass 265/265 controls and kill 328/328 designated mutants per mode.
The two complete discoveries each run 2,459 tests and preserve two managed
Chromium socket errors plus 23 skips; they do not establish regression 100%.

The removed accessibility audit is recoverable at blob
`df4738e0df42b7f6ae320482be86194ce2d4bd66`; its frozen F973 evidence
manifest is unchanged. The removed resilience driver is recoverable at blob
`6b36d770624c846f2d6411b7a55d20885954019e`. Neither driver was documented
or referenced by the current exercise graph. Removal is maintenance reduction,
not accessibility, resilience, mathematical, scientific or G11 acceptance.
No command here is the final federation G0--G11 orchestrator.

## Current retirement correction — 9 November 2026

This candidate starts from Main
`e18798544f16479436283d71689ae635a1817b20`. The bounded census commands are:

```sh
python3 -B -S tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -B -S -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
```

At exact retirement commit `724cb93bd6f3fdd0e407d48c5c3f267eb4c5bef0`,
the reports are byte-identical at SHA-256
`7ad72c9771a5859b465f7a4c2dc668a59c917a7a7d3770ddb0b6614ea8583455`,
contain zero production findings and exactly 23 retained documentation or
no-current-exercise tools, and exit 1. The current G11 verification commands
also pass 265 tests and kill all 328 designated mutants in normal and
optimized modes. G11 remains FAIL.

The removed `tools/atlas_formal_evidence_browser_check.py` was not a current
qualified certifier: current code imported only its `identity` and `digest`
helpers, while no workflow exercised its acceptance path. The exact source is
recoverable at Git blob `9576fd34806528484a3898665c19cabe9eb3797c` and the
preceding Main tree. `tools/atlas_accessibility_regression.py` and
`tools/atlas_source_bridge_browser_check.py` now carry those small functions
locally; their purpose, commands and bounded scope remain in the current site
verification guide, and their 11 runner/adverse tests pass in both modes.
Removing an unsupported executable surface is not runtime, accessibility,
formal-alignment, mathematical or scientific acceptance.

Durable v135 and the exact sequential Main/Math-/Workspace state are recorded
in [STATUS.md](STATUS.md#current-g11-retirement-candidate--9-november-2026).
No final orchestrator is admitted and no registry command yet runs one bound
federation G0--G11 pass.

## Current registry correction — 9 November 2026

This candidate starts from Main
`6deca3198c4b11b2d1208df904f5b942cd3e4bfb`. The exact current bounded G11
command remains:

```sh
python3 -B -S tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -B -S -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
```

The current census contains zero production findings and exactly 24 retained
documentation or no-current-exercise tools; it exits 1, so G11 remains FAIL.
The older 32-tool results below remain exact historical outcomes and are not
rebound to the current tree. Durable checkpoint v134, including exact Main and
Workspace integration receipts and byte-readback hashes, is registered in
[STATUS.md](STATUS.md#current-serial-integration-correction--9-november-2026).
No final orchestrator has been admitted and no command in this registry yet
runs G0 through G11 over one bound federation snapshot.

## Formal gate checker

- **Purpose:** run the Main formal checks, including the pinned Lean toolchain,
  exact source checks and retained negative controls documented by the formal
  contract.
- **Command:** `python -B tools/formal_gate_check.py --run-lean`
- **Verification:** follow
  [docs/FORMAL_VERIFICATION.md](docs/FORMAL_VERIFICATION.md) and
  [docs/FORMAL_REQUIRED_CHECKS.md](docs/FORMAL_REQUIRED_CHECKS.md); retain the
  actual build, kernel, axiom and negative-control output.
- **Scope:** Main's documented formal component only. It does not run the full
  federation, prove scientific alignment or substitute for G0–G11.

## G11 bounded census

- **Purpose:** report Python stubs, code-comment markers, no-op workflow steps
  and missing static documentation/test references in one tracked Git tree.
- **Commands:**

  ```sh
  python3 -B -S -m unittest tests.test_g11_census
  python3 -B -S -O -m unittest tests.test_g11_census
  python3 -B -S tools/cbz/g11_mutation_selftest.py
  python3 -B -S -O tools/cbz/g11_mutation_selftest.py
  python3 -B -S tools/cbz/g11_census.py --rev <commit> --json census.json
  ```

- **Verification:** the unit suite and mutation self-test must pass in both
  modes; a census exit of 0 means only that this implementation found no
  production finding in its declared paths and rules.
- **Scope:** static bounded triage. It does not establish runtime behavior,
  semantic placeholder absence, Layer A clearance or G11 admission. Full
  limits are in [docs/cbz/G11_AUDITOR.md](docs/cbz/G11_AUDITOR.md).

## Federation drift crawler

- **Purpose:** discover the federation from the Workspace seed and check pin,
  registry, topology and literal Lean-interface consistency.
- **Commands:**

  ```sh
  cd tests
  python3 -B -m unittest test_cbz_drift
  python3 -B -O -m unittest test_cbz_drift
  cd ..
  python3 -B -S tools/cbz_drift/crawl.py \
    --seed d6g8k5htny-coder/Universal-Law-Workspace \
    --search <checkout-directory> --fetch --at pins --json drift.json
  ```

- **Verification:** both synthetic-federation suites, including the registered
  source mutants, must pass. A current crawl must retain BLOCK and INFO output.
- **Scope:** source-level pin and interface drift under the documented parser.
  It does not elaborate Lean, expand macros, prove declarations or complete
  G2–G4. See [tools/cbz_drift/README.md](tools/cbz_drift/README.md).

## Pin-aware Layer A source composition (G1 component)

- **Purpose:** compose the dynamic drift-crawler graph with exact-vector Git
  blob scans by the existing Layer A lexer. The tool does not edit either
  component. It requires exactly twelve named sibling repositories, resolves
  topology from the selected seed's pins/manifests/registry graph, verifies
  every reached repository against the published vector, and scans all vector
  repositories at their exact commits. A Gitlink is scanned only through a
  reached vector child whose selected commit equals the Gitlink object.
- **Commands** (run from a Main checkout containing the tool at the selected
  Main commit; reports and the published vector must be outside the clones):

  ```sh
  python3.11 -B -S -m unittest -v tests.test_cbz_layer_a_federation_scan
  python3.11 -B -O -S -m unittest -v tests.test_cbz_layer_a_federation_scan
  python3.11 -B -S tools/cbz/layer_a_federation_scan_selftest.py
  python3.11 -B -O -S tools/cbz/layer_a_federation_scan_selftest.py
  python3.11 -B -S tools/cbz/layer_a_federation_scan.py \
    --root "$CBZ_ROOT" --vector "$CBZ_VECTOR" \
    --seed d6g8k5htny-coder/Universal-Law-Workspace \
    --json "$CBZ_EVIDENCE/g1-layer-a.json"
  ```

- **Self-verification:** the ten synthetic Git-federation tests exercise a
  clean 12-repository graph, exact child scans, a Layer A violation in a
  reached child, mismatched HEAD, missing child, malformed vector, duplicate
  JSON keys, crawler BLOCK propagation, selected-tool source mismatch, and
  evidence/vector placement. The mutation self-test has one whitespace-only
  truth-preserving control and eight independently designated false controls;
  only selected assertion failures count as refutations. Survivors and invalid
  executions are separate outcomes. Run both test and mutation suites normally
  and optimized.
- **Output/status:** reports bind vector bytes, repository commit/tree IDs,
  crawler findings, every scanned Lean blob and the three selected Main tool
  hashes. `COMPONENT_COMPLETE_REVIEW_REQUIRED` is not a gate PASS. Missing or
  inconsistent topology, unsupported blobs, scanner violations, or source
  drift block the component. Existing reports are never overwritten.
- **Scope and G0–G11 binding:** this discharges only the mechanical dynamic
  topology plus pinned-blob scanning portion of G1. It cannot perform semantic
  mathematical review, interpret A3 findings, elaborate Lean, execute kernel
  gates, or establish the complete declared G1 domain. It reports
  `G1_COMPONENT_ONLY`, `semantic_mathematical_review=NOT_PERFORMED`, and
  `final_g0_g11=NOT_CLAIMED`. G0 and G2–G11 remain separately bound to their
  registered procedures and the one final exact-vector federation run remains
  mandatory. No theorem, scientific, or CBZ-0 status follows.

## Empirical statement check (G12 component)

- **Purpose:** exact-arithmetic sampled checks for registered Lean statement
  classes and finite discrete models.
- **Commands:**

  ```sh
  python3 -B -S -m unittest tests.test_cbz_statement_fuzz -v
  python3 -B -O -S -m unittest tests.test_cbz_statement_fuzz -v
  python3 -B -S tools/cbz/statement_fuzz.py --package formal --selftest --json report.json
  ```

- **Verification:** the full registered self-test and mutation contract must
  pass in both modes; unsupported constructs remain named and fail closed.
- **Scope:** bounded empirical corroboration only. PASS and CORROBORATED are
  not kernel proof or scientific acceptance. G12 is registered context, not a
  replacement for the required final G0–G11 pass.

- **2026-12-18 unintegrated candidate:** exact rational interval enclosures in the local candidate support
  `Real.exp` and positive-rational `Real.log` within explicit range/bit caps.
  Taylor/Lagrange and atanh-series tail bounds are documented in GOVERNANCE.md.
  All true interval-backed results remain CORROBORATED (never PASS); a false
  result is emitted only from separated certified intervals, and overlap or
  unsupported domains fail closed. Initial self-verification was 88 unit tests
  in normal and optimized modes plus the registered package self-test and
  mutation self-test, all bound to the implementation commit/tree. The self-test injects
  an independently false `statement ∧ (0 = 1)` control, records comparison-edit
  candidates as FAIL, surviving HOLDS, or UNSUPPORTED, and checks declared
  positive-context weakenings separately. This is G12
  evidence only: it neither establishes theorem proof nor substitutes for
  observed G0–G11 in one final federation run. The initial Git CLI publication
  attempt failed before authentication and was not retried. The same executor
  used the connected GitHub route to open draft [Main PR #825](https://github.com/d6g8k5htny-coder/main/pull/825)
  at head `300b3197317d7a0d2b18c26c92f8c194ab9d3162`; no source was integrated.
  Its required `Public results intake` run `50276969919` returned
  `startup_failure`; ordinary PR workflows were still running at the recorded readback.
  Source SHA-256: interpreter
  `9e0b382990d7b1818c83e11aa2f5c7a955eabb87336e7c92758e96a18e1e0880`; tests
  `ce88e3bff6d0fd252ee2c17cc0c99839d50b4f14e0e78cc9a4c45943887bcda4`.

- **Mutation-contract repair:** the first 88-test result is not a valid adverse
  mutation qualification. A nested-implication counterexample showed that a
  comparison-negation candidate can survive because its premise is impossible;
  therefore those edits are candidates, not independently false controls.
  The repaired self-test detects a separate exact `0 = 1` false control and
  reports candidate survivors and invalid evaluations distinctly. On the
  repaired exact tree, 89/89 unit tests pass in both modes; the 59-target
  package reports 59/59 PASS, detects 59/59 independent false controls,
  evaluates 184/184 comparison-edit candidates as refuted (no candidate
  survivor or invalid evaluation in those modules), accepts 24/24 declared
  truth-preserving weakenings, and reports all 15/15 declared statement
  controls FAIL. The nested-implication regression records two candidate
  survivors while its independent false control is detected. Candidate counts
  are not counts of independently false controls.

## Additional active bounded tools

### Architecture producer identity binding

- **Purpose:** bind producer output to current commit, repository, run,
  attempt, receipt and artifact identity strings.
- **Command:** in the hosted ephemeral runner,
  `python3 -B -S tools/architecture_check_binding.py --expected-commit "$GITHUB_SHA" --expected-repository "$GITHUB_REPOSITORY" --expected-run-id "$GITHUB_RUN_ID" --expected-run-attempt "$GITHUB_RUN_ATTEMPT" < producer-input.json > producer-binding.json`.
- **Verification:** `tests/test_architecture_binding.py`, run in both modes by
  `.github/workflows/research-architecture.yml`.
- **Scope:** validates identity strings from at most 64 KiB of stdin. It does
  not validate archive bytes, receipt contents, mathematics or scientific
  status.

### Current inventory acquisition projection

- **Purpose:** produce deterministic, all-or-nothing current
  content-association annotations without mutating the supplied inventory.
- **Command:** import `project_current_acquisitions` from
  `tools/current_inventory_acquisition.py`; there is no standalone CLI.
- **Verification:** `tests/test_current_inventory_acquisition.py`, included
  in both `test_current_site*.py` modes by
  `.github/workflows/current-site.yml`.
- **Scope:** accepts only the registered Main and Math- repositories and
  complete-file byte counts no greater than 16 MiB. It does not perform
  scientific review, applicability, acceptance or graph binding.

### Current-site publication custody

- **Purpose:** retain prepared and observed Pages receipts on the fixed
  `codex/site-publication-receipts` metadata-only branch.
- **Commands:** `.github/workflows/current-site.yml` runs
  `python3 -B -S tools/current_site_publication.py restore`, then
  `package`, `prepare` and `observe` with the workflow's bounded paths.
- **Verification:** `tests/test_current_site_publication.py`, included in
  both `test_current_site*.py` workflow modes.
- **Scope:** requires Main, `refs/heads/main`, the tested checkout and a push,
  schedule or dispatch context. It does not execute downloaded code, change
  the source branch or force-update a ref. Receipt members are bounded as
  declared by the tool.

### Dependency source bindings

- **Purpose:** record the pinned Math- path, blob, byte and digest identities
  behind dependency-atlas node fingerprints.
- **Command:**
  `python3 -B -S tools/dependency_source_bindings.py --math /path/to/Math- --check`.
- **Verification:** `tests/test_dependency_source_binding.py`.
- **Scope:** read-only Git plumbing against the Math- checkout pinned by
  `docs/site/dependency-source/PROVENANCE.json`. Digest agreement is byte
  identity only, never proof validity, independent review or scientific
  acceptance. Omitting `--check` writes the configured fixture.

### Formal source/execution context binding

- **Purpose:** bind an unchanged successful formal receipt and its log digests
  to separate Math- source and Main execution repositories.
- **Command:** the hosted replay runs
  `python3 -B -S ../operations/tools/formal_execution_context.py --source . --operations ../operations --expected-commit 867d9e34b60186ff46ab5b3ecf8ad5ba6a5cc8b4 --run-id "$GITHUB_RUN_ID"`.
- **Verification:** `tests/test_formal_execution_context.py`, run in both
  modes by `.github/workflows/release-snapshot.yml`.
- **Scope:** accepts only Math- as source and Main as execution repository,
  requires a kernel-checked receipt and writes a separate execution context.
  It is custody, not independent alignment or scientific acceptance.

### Periodic H0 pilot custody

- **Purpose:** retain bounded raw output, source identity and failure state for
  the hosted periodic H0 pilot without scientific promotion.
- **Commands:** `.github/workflows/periodic-h0-pilot.yml` runs
  `python -B -S tools/periodic_pilot_custody.py init`, `run`, and under
  `always()`, `seal`.
- **Verification:** `tests/test_periodic_pilot_custody.py` in both modes and
  `tests/test_periodic_pilot_custody_oserror.py`.
- **Scope:** requires the declared hosted-pilot context and enforces the
  source/output/log bounds in the tool. Runner identity is claimed, not a
  native API attestation; this is custody, not archive readback, independent
  review or a theorem verdict.

### Site-graph output capture

- **Purpose:** retain bounded original stdout/stderr prefixes and observed byte
  counts and hashes for the hosted site-graph control lane.
- **Command:** `.github/workflows/site-graph-projection.yml` runs
  `python3 -B -S tools/site_graph_capture.py --mode "$CONTROL_MODE" --output "$RUNNER_TEMP/site-graph-projection"`
  in normal and optimized modes.
- **Verification:** `tests/test_site_graph_capture.py`; the child suite is
  `test_site_graph*.py`.
- **Scope:** trusted hosted-runner argv only, with the documented time, stream,
  aggregate, metadata and package bounds. It is output custody, not a sandbox
  or cumulative-emission guarantee; overflow, timeout or incomplete
  collection is refused even when the child exits zero.

### Current-site native registry APIs

- **Purpose:** validate and construct native registries and current bundles
  from already admitted bytes and immutable metadata.
- **Command:** use `validate_native_registry`,
  `admit_current_native_bundle`, `build_native_registry` or
  `validate_native_progress` from
  `tools/current_site_native_registry.py`; no standalone CLI is present.
- **Verification:** `tests/test_current_site_native_registry.py` and
  `tests/test_current_site_native_base.py`, run in isolated normal and
  optimized modes by their two named hosted controls.
- **Scope:** does not acquire artifacts, rerun archive admission, establish
  custody, publish, restore files or confer scientific authority. Refusals are
  `ValueError`; registry limits are documented by the module.

### Google Drive identifier scan

- **Purpose:** locally scan added range text, in-range commit messages and
  patches, and an optional pull-request body for Drive-shaped identifiers.
- **Commands:** `python -B tools/privacy/drive_id_scan.py --base BASE --head HEAD`;
  optionally add `--body pr.txt`, or use `--body -` for stdin.
- **Verification:** `tests/test_drive_id_scan.py`.
- **Scope:** local reviewer tool `OPPRIV-SCAN-01`, not a required check. It
  changes no workflow or settings and has no scientific effect. Matches are
  redacted to four characters; exits 0, 1 and 2 mean clean, hit and invocation
  or Git failure respectively.

### Semantic-memory Task1 fixture control

- **Purpose:** produce Task1 structural reports, verify one report or perform
  the frozen benchmark admission.
- **Command:**
  `python3 -I -B -S tools/semantic_memory_experiment.py prepare-report --fixtures experiments/semantic_memory/fixtures`;
  the other admitted modes are `verify-report` and `admit-benchmark`.
- **Verification:** `tests/test_semantic_memory_benchmark.py`, run in isolated
  normal and optimized modes by
  `.github/workflows/semantic-memory-experiment.yml`.
- **Scope:** Task1 synthetic fixtures only, not semantic retrieval or
  installation. It loads only the adjacent reviewed benchmark module, with
  the source and output limits declared in the wrapper.

### Native unittest timing probe

- **Purpose:** run native `unittest` while writing an ordered, flushed JSONL
  sidecar of invocation, per-test timing and native outcomes.
- **Command:**
  `python -B -S tools/unittest_timing_probe.py NEW_JOURNAL discover ...`;
  the journal must not already exist and remaining arguments are native
  `unittest` arguments.
- **Verification:** `tests/test_architecture_unittest_timing_probe.py`,
  included in both `test_architecture_*.py` hosted modes.
- **Scope:** adds no timeout, retry, filter, signal handler or scientific
  verdict. Flush is not `fsync`; this is a trusted-process diagnostic, not
  hostile-test containment or attestation.

## Restored bounded replay controls

- **Purpose:** rerun the retained Python validator and three registered mutants
  in both interpreter modes for the preserved additional kernel evidence.
- **Command:** from `cbz/evidence/kernel/additional/replay-tool/`, run
  `python3.11 -B -S run_mutations.py --output <new-directory>`.
- **Verification:** preserve the generated result and logs; compare their
  source binding with the README and retained historical outcome.
- **Scope:** this validates the documented Python replay tool. It neither
  authenticates a historical execution nor performs a Lean kernel replay.

## Current-tree G11 residue retained

The workflow-scope defect recorded by the preceding canonical-surface change
was repaired and merged normally as Main #762,
`c4db7562640817ab5f23119571030851b964472c`. Its exact-head controls passed
39/39 in both modes and killed 76/76 designated mutants in both modes,
including a new adverse control that removes the step-scope guard.

A current-tree census was then run in both modes:

```sh
python3 -B -S tools/cbz/g11_census.py --rev HEAD --json /tmp/g11.json
python3 -B -S -O tools/cbz/g11_census.py --rev HEAD --json /tmp/g11-opt.json
```

At #762's qualified head, both modes produced byte-identical reports
(SHA-256
`86b7139fc1c2d308c1746132e1d3dd070fc6c393c4e0ba9a1aa0223d35c6feb2`).
The seven false `defaults.run` findings were absent, while 55 documentation or
static-exercise findings remained. Main #763 closed the seven
documentation-only gaps. The subsequent review-repaired attribution source
`8038863c04cc96acfcfc0d2953ab8575ccce213e` (parent
`d962c4e1593cd3b35d655aee9c7a582da6b63ca3`, tree
`de8e2c664116803643cfda2f324756e7716c57af`) recognizes explicit local path
bindings only when delivered to trusted Python execution/loading APIs,
reachable forwarding wrappers, or named Node child-process imports. It was
qualified locally at exact-tree commit
`1616b31889a8b242ff6950dbd7af4d437e54648c`. Fresh execution passed 256/256
controls and killed 321/321 designated mutations in both modes with
zero skips; the
sealed mutation-inventory SHA-256 is
`d7021d5cc7e464c423335c7b56b67b5ef1844c09865683d728a998e1661a5652`.
The normal and optimized mutation receipts are byte-identical, 199,677 bytes,
SHA-256 `367a13fed18c0880fcc73590ffb1f615bb48ba1baf76ecc621f427637f31f687`. The exact-
tree normal and optimized censuses were byte-identical (SHA-256
`bcd9605e448a4e3d121f8e9a03733190f376367e5c2ab690b17a90675605ef8f`,
56,059 bytes each),
with zero production findings and exactly 32 no-current-exercise or documentation tool
candidates; both runs exited 1. Adverse controls refuse mere path
credit from helper-mediated writes on unresolved Python branches, quoted
JavaScript import text and unreachable JavaScript URL initializers. The
function-scope URL control invokes the defining helper so scope leakage remains
independently mutation-tested. Those three repairs account for review/adverse
defects 141–143. An additional adverse control maps an
aggregate mutation through a helper parameter back to the caller argument on
an unresolved branch; a paired positive control proves local parameter
rebinding does not leak. Three additional review controls require all enclosing
JavaScript branches to select a call, require a proven first iteration for
`while`/`for` bodies, and reject process calls after direct helper
`return`/`throw`; the duplicate parameter-alias review is preserved but counted
once. Two older unresolved review findings additionally capture an augmented-
assignment target before RHS helper effects and defer JavaScript parameter
default initializers until invocation. Three older unresolved findings now
invalidate trusted Python imports after possible branch rebindings, terminate
JavaScript loop tails after direct `break`/`continue`, and reject process-call
credit inside unsupported `switch` selection. Four newest controls retain
unresolved-branch class-construction effects while deferring method bodies,
map helper definition-time parameter mutation to the bound caller argument,
continue JavaScript optional-chain suppression through repeated named-property
hops, and defer computed-name instance-field initializers until construction.
Three latest controls extend optional-chain suppression through computed
accesses and intermediate calls, defer computed-name class/object methods, and
recognize semicolonless instance-field boundaries. Three newer controls propagate helper class-construction mutation to
the bound caller argument, reject downstream activation after unsupported
JavaScript `await`, and balance nested computed method names before deferring
their bodies. Five newest controls interleave leaf stores inside one
destructuring target, defer quoted methods, balance nested computed field names,
snapshot destructured values before target effects while preserving nested
aliases, and retain execution credit for class static-block assignments. The
three latest controls unpack nested targets when reached, defer quoted/numeric
instance-field initializers, and enforce termination within static blocks. Two
newest controls extend numeric field deferral to exponent, leading-decimal and
separator forms, and preserve evaluation of a static-block `throw` operand
before suppressing its tail. Four further controls propagate mutation through
an omitted mutable-default helper parameter, discover parameter aliases inside
nested helper statements, defer numeric-name class/object methods, and defer an
instance field literally named `static`. Two newest controls preserve a
definition-time captured mutable default after its expression name is rebound
and make helper-alias origin tracking branch-sensitive, selecting literal
branches and unioning unresolved branches. Mutation-time origin snapshots keep
an earlier alias mutation after later local rebinding, while recursive captured-
default invalidation reaches nested aggregates and surviving external aliases.
Mutation-time and final helper-alias origins are unioned, so helper-induced
mutation after a rebinding cannot suppress either caller aggregate. Annotated
assignments with values propagate formal-alias provenance, while annotation-
only assignments leave the existing binding unchanged. Nested helper mutations
now retain their exact call-site formal origins, and a precomputed mutation map
bounds recursive helper graphs. Class heritage expressions are delimiter-
balanced before either instance fields or static blocks are classified. The
initial native implementation `3f3dc9166a79b7d0bb7ec97b6422621a7da90f85`
failed both whole-tree censuses with `RecursionError` and receives no credit.
The stronger call-site capture makes the older defect-196 union mutant
equivalent; that mutant is retired explicitly while its historical RED control
remains. Six newest repairs skip nested class/function expression bodies during
outer class-body discovery, visit ordinary and annotated assignment right-hand
sides before formal-alias rebinding, balance multiline computed names, fail
closed on malformed class structure, preserve valid `#class`/`#function`
private-name execution, and exclude import/export specifier reserved words from
expression-keyword reachability. Exact ordering mutants retain RHS traversal;
the earlier 319/320-case harness attempts receive no credit. The distinct defect
count is 206.
Four preceding controls require pre-argument Python call-target capture,
balanced JavaScript parameter scopes, actual default-argument delivery, and
fail-closed catch-handler reachability. Three adjacent controls cover nullish
short-circuit selection, regular-expression literal masking and propagation of
termination from a completed standalone block. Three further controls retain
function-definition-time effects under unresolved branches, map aggregate
mutation through a helper-local parameter alias to the caller, and reject
optional-call argument execution without a proven call. Adverse controls
also interleave chained-assignment target stores and effects, retain
lambda-default possible effects, reject unproven optional property/computed
subexpressions, defer unconstructed instance-field initializers, and mask
regular expressions after JavaScript control headers. Adverse controls
also refuse mere path
credit from stale assignment-target effects, unresolved comparison suffixes,
unresolved eager-comprehension effects, uninvoked JavaScript method bodies and
literal-true dead `else` arms. They also refuse mere path
credit from unknown Boolean/wrapper branches that may mutate provenance,
incomplete URL initializers, unselected JavaScript conditional arms,
non-string aggregate conversion, helper calls missing required arguments, and
module-name fallback through an enclosing closure binding. They also refuse
mere path credit after unknown conditional-expression effects, calls that
cannot bind a helper or wrapper signature, assignment-expression import
rebinding, tuple `+=` alias conflation, unbraced literal-false JavaScript
branches, concise arrow bodies, quoted URL declarations, or mutable URL-object
alias escape. Positive controls cover annotation-only imports, bounded
`unittest` lifecycle order, and positional, keyword, default, `*args` and
`**kwargs` aggregate identity. General lifecycle mechanisms and dynamic
language semantics remain outside this bounded static analyzer. They also
refuse mere path credit from multiline source-line resorting, possible loop writes, class or
repeated-helper frame leakage, subprocess shell/positional/executable
ambiguity, a shadowed JavaScript `URL` constructor, mutated URL properties and
unproven JavaScript short-circuit calls. The supported subprocess surface is
one ordinary argv positional argument with `shell` absent/false/none,
`executable` absent/none and no `**kwargs`; unsupported forms fail closed.
URL construction must resolve to the unshadowed intrinsic and remains valid
only until the binding or a rooted property may be written. Repeated Python
helper calls receive fresh local bindings, imports and nested definitions while
declared global/nonlocal effects retain their documented destinations. Adverse
controls also refuse mere path
mentions retained through exception-boundary helper/wrapper identities or
exception target bindings; unsupported literal comprehension sources; scripts
after unknown, attached command-mode, or exit-only interpreter options;
assignment-expression and nested-aggregate alias staleness; decorated
forwarding wrappers; and URL names delivered only in child-process options.
They also refuse mere path
mentions caused by stale bindings after unproven exception branches, wrapper
discovery in those branches or in empty/unconsumed comprehensions, execution
after a terminating `finally`, outer JavaScript URL provenance hidden by a
destructured lexical binding, or helper-local treatment of a `nonlocal` static
assignment. They also refuse mere path
mentions through generator-method creation, comprehension-target leakage and
unreachable Boolean operands during wrapper discovery. They also refuse mere path
mentions, fake same-named APIs, interpreter command-mode arguments, unreachable
helpers, arbitrary unknown branches and JavaScript same-line decoys outside the
selected child-process call. Filesystem-root traversal terminates and reachable
function-local process imports remain creditable. Destructured targets receive
only corresponding resolved values; unsupported shapes are left unresolved.
Reachable parameter rebinding invalidates wrapper forwarding; unresolved local
shadows do not fall back to module values; and quoted or property-only
JavaScript names are not expression evidence. Forwarded commands receive the
same interpreter command-mode filtering as direct calls, augmented assignment
replaces or clears stale static values, and property calls cannot impersonate
trusted named imports. Unknown command elements retain position, so an unknown
prefix refuses attribution while a dynamic suffix after a proven tool does not
erase the proven prefix. Boolean `or` is left-to-right, local callees cannot
inherit module wrappers, quoted JavaScript calls remain data, and resolved
starred elements, `unittest` lifecycle methods and trusted loader wrappers are
recognized. Class methods do not register as bare module wrappers. A known
conditional expression selects only its taken command branch; unknown
alternatives receive evidence only from the intersection of every branch. An
intervening JavaScript assignment invalidates an earlier URL binding. The
entire argument list of `pathlib.Path` participates in resolution, element or
slice assignment clears its root static aggregate, and a function parameter
shadowing a named JavaScript child-process import blocks attribution within
that function. Interpreter mode switches are interpreted only before the
selected script; wrapper element writes invalidate forwarding; helper-local
invalidations remain unresolved instead of inheriting module bindings; and
JavaScript default initializer references do not shadow their imported
callees. Recognized interpreter options consume their operands before script
selection, command-list element writes invalidate every resolved identity
alias, and a function parameter shadows a same-named JavaScript URL binding
within that function. Supported list-mutator calls invalidate command provenance
and all resolved aliases; same-function JavaScript declarations shadow named
child-process imports; and local URL declarations cannot escape their function
scope. These are finite static rules, not general runtime semantics. The
scanner also invalidates shared wrapper-parameter provenance through aliases,
rejects calls through a wrapper name after that binding is reassigned, and
checks JavaScript declarations in every lexically containing function. The
wrapper scanner now stops after unconditional `return`/`raise` statements, and
deferred callers carry their actual module activation point into module-wrapper
availability and reassignment checks. The
scanner also clears a previous forwarding registration when a later
same-named function definition is non-forwarding, preserves list identity
across `+=` for alias-aware mutations, and refuses JavaScript process calls in
literal-false branches or uncalled named helpers. The
scanner evaluates deferred Python bodies in activation order and requires
JavaScript helper calls to have a reachable module-rooted invocation chain.
Only callbacks passed to an imported `node:test` identity are recognized as
test roots; this restores the actual museum-conditional test path while an
arbitrary callback API remains untrusted. The temporary 30-tool result remains
historical. The
scanner also invalidates branch-written bindings at a supported `is None`
join rather than combining mutually exclusive states. An imported `node:test`
callback root requires both a reachable registration call and an unshadowed
registrar identity; helper-local or nested registrations without a reachable
module chain remain untrusted. The
scanner analyzes supported cache-guard alternatives in isolated fail-closed
binding environments and expands reachable Python helper effects at the call
position before continuing the caller. Declared Python `global` writes target
the module environment; element/slice deletion invalidates resolved command
aliases; and rebound JavaScript helpers do not provide reachability. The
scanner also invalidates wrapper forwarding on deletion, excludes declared
globals from helper-local static shadows, and resolves JavaScript helper calls
against the nearest lexical declaration. Each rule is covered by a dedicated
control and designated mutant. The
scanner also applies Python argument helper effects before enclosing-call
attribution, rejects reassigned Python helper bodies, and validates deferred
JavaScript module URL bindings at reachable activation points. The
scanner captures each Python argument's static value at evaluation while
invalidating shared list objects after later mutation, and evaluates assignment
RHS helpers before target rebinding. It likewise captures list and tuple
elements in left-to-right evaluation order and recognizes module-level
JavaScript lexical-block declarations as shadows of imported callees. Captured
sequence values also propagate through supported concatenation; ordinary
helper traversal stops after definite termination, including selected literal
branches; and destructured lexical declarations participate in JavaScript
callee shadowing. Named concatenation operands retain their evaluation-time
values across later operand effects; selected branch traversal stops after
definite termination inside the branch; and semicolonless lexical declarations
shadow imported callees under ASI. Repeated sequential Python helper calls are
each expanded while active-call identity bounds recursion; declared `global`
reassignment invalidates the module helper used by later calls; and literal
Boolean short-circuiting excludes an unreachable operand. Literal conditional
expressions traverse only a proven selected arm, while coroutine creation does
not execute an async helper body; general coroutine activation remains outside
the bounded scanner. Async forwarding wrappers and generator functions are not
executed by object creation; comprehension bodies require proven iteration,
generator expressions require consumption, chained comparisons respect a
proven false prefix, and lexical JavaScript URL bindings remain block-bounded. The
stricter source newly exposes `tools/atlas_formal_source_bridge.py`; the former
28-tool result remains historical and is not rebound. Static evidence is not
runtime proof. Exact dormant dispositions and the final orchestrator remain
unfinished; G11 is FAIL.
Forwarding-wrapper conditional expressions now follow only a proven selected
arm. Declared `global`/`nonlocal` wrapper reassignments target their destination
scope in execution order; lambda creation evaluates defaults but not its body;
and declared `nonlocal` helper reassignment invalidates the nearest enclosing
active helper. Dedicated adverse controls and mutants cover these finite rules.
Wrapper forwarding is registered only after call arguments have applied their
effects; chained comparisons stop after a proven false prefix in wrapper
discovery; and exception handlers/`else` bodies remain uncredited without
proven exception flow while `try`/`finally` bodies are retained.

## Missing final orchestrator

No documented command in the current default runs G0 through G11 over one
common federation snapshot and emits one source-bound receipt. Therefore tool
criterion 9, cold-start criterion 11 and the final-pass requirement remain
unawarded. A future orchestrator must fail closed, preserve every failure,
record exact sources and tool versions, and carry its own adverse tests and
mutations before admission.

## Recovered tracked-source inventory — 9 November 2026

- **Purpose:** capture and verify tracked bytes, Git state and explicitly
  supplied source/receipt bindings for one to twelve named local checkouts.
  Originally recovered unchanged at commit
  `1e58f4d9fef8ea9016fc8e46e67a5f7dd33883dd` from Main PR695 head
  `82d9e480a51b946b3e74525ccf32139129d37d28`; tool blob
  `58f5cafbe151f7304ee9ea35b6fc46859d35630f`, test blob
  `ac8e5edc832ae9ded7ecad134264d3bd1f1871c5`.
- **Commands:**

  ```sh
  python3 -B -S -m unittest discover -s tests -p test_cbz_inventory.py -v
  python3 -B -O -S -m unittest discover -s tests -p test_cbz_inventory.py -v
  python3 -B -S tools/cbz_inventory.py generate --root /path/to/checkouts --repositories main Math- --output /outside/checkouts/inventory.json
  python3 -B -S tools/cbz_inventory.py verify --root /path/to/checkouts --repositories main Math- --manifest /outside/checkouts/inventory.json
  ```

- **Historical unchanged-recovery self-verification:** CPython 3.12.14 ran 75/75 retained tests in
  normal and optimized modes, exit 0 with no top-level skips, errors or
  failures. Each suite exercised nine intended source mutants with the retained
  classifier limits documented in the recovery guide.
- **Observed source roundtrip:** generate and verify exited 0 for nine explicit
  federation checkouts, 27,826 tracked entries and eight gitlinks, without
  classifications. Both explicitly returned `cbz_green: false` and
  `semantic_claim_completeness: false`. Exact sources, commands, evidence and
  retained mutation-classifier limits are in
  [the recovery guide](docs/cbz/INVENTORY_RECOVERY.md).
- **Scope:** source/state and declared-binding integrity only. Dirty state is
  recorded, not rejected. A supplied CLOSED receipt is not authenticated kernel
  execution; supplied quarantine strings do not establish logical isolation or
  the complete current governance contract. No old catalogue or classification
  is admitted. This addition is not the missing final orchestrator and awards
  no global gate or criterion. Maintenance owner: none; standard library and
  local Git only.

### Current repair: isolated status metadata

Review found that the original filter preflight could race: a new clean filter
executed before a later configuration refusal. Status now uses private fixed
Git metadata, captured detached HEAD, a bounded copy of the worktree index and
explicit common objects. No source config/commondir/info files are imported;
ambient attributes/ignores are suppressed, and persistent late filters are
refused after safely isolated status. Split-index dependencies fail closed.
Reported status uses that fixed policy plus working-tree attributes/ignores,
so source-info/global ignore preferences cannot hide untracked paths. Temporary
metadata stays outside the common checkout parent, using `/var/tmp` when the
default temporary directory lies inside it. The unchanged-recovery blob table
and 75-test receipt above remain historical provenance. The repair has six
additional controls, including a status-isolation bypass mutation; complete
current-suite commands and qualification limits remain in the recovery guide.
CPython 3.12.14 ran the repaired suite in normal and optimized modes: 81/81
tests per mode, exit 0 with zero top-level skips/errors/failures, exercising ten
declared mutants. Tool/test source digests matched before and after both runs.
Fresh nine-checkout generate and verify each exited 0 with 27,826 entries,
zero classifications and false certification flags. These receipts bind the
repaired tool source and the recorded parent checkouts; they do not qualify a
later candidate integration tree or award a final gate.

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
