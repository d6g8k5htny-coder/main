# CLOSED Transition Evidence Completeness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Check that one proposed non-CLOSED to CLOSED transition has internally consistent source, fuzz-report, kernel-receipt, control, log, Git commit and tree evidence, without changing any status.

**Architecture:** An offline Python standard-library CLI reads a strict transition record and separately stored evidence. It verifies exact SHA-256 pins and Git identities, rejects incomplete/unsupported fuzz coverage and weak/missing controls, and reports only `EVIDENCE_COMPLETE_FOR_REVIEW_ONLY` with `may_close: false`.

**Tech Stack:** Python standard library, Git CLI, unittest, temporary local Git repositories in tests.

**Spec:** Owner master directive at main #686 comment 6511339492 (attachment SHA-256 `83ac6552fc6406e95213a1cfd6e8636095215e11aac6e3db473cd42c22275a8b`), intent-locked CBZ-0 addendum, and current Main `GOVERNANCE.md` at `a94c8af2182dfccc5549ae92b158b405f4c5de4c`.

## Global Constraints

- Preserve immutable Layer A and do not alter theorem sources, manifests, governance, G0–G11 or workflows.
- Empirical sampling can falsify or corroborate only; it never certifies a bound or replaces kernel/axiom evidence.
- No positive checker result changes a register or claims proof, scientific acceptance, tool admission, or CBZ-0 completion.
- Treat unsupported targets, missing topology/coverage, malformed evidence, and changed hashes as HOLD.
- Bind every output to exact repository, commit, tree, manifest, target, report, receipt and log identities.

## Review Focus

- Empty, unsupported or partially covered fuzz report → reject transition.
- Stale source, manifest, commit, tree, receipt or log → reject transition.
- False/empty clean-control or adverse-control evidence → reject transition.
- Duplicate JSON keys, unsafe paths or symlinks → reject transition.
- Positive local consistency result misread as proof/authorization → output and docs must explicitly forbid this.

## Approaches

- Wire a new guard into the live transition workflow now: rejected for this slice because exact transition-path ownership, hosted provenance, and current G0–G11 binding are not established.
- Build an offline evidence-consistency checker and adversarial fixtures: selected because it delivers a bounded, independently reviewable component without making a gate or state change.
- Treat the existing fuzz harness as sufficient by itself: rejected because fuzz output cannot substitute for exact-source kernel/axiom receipts or prove a bound.

## Scope and interfaces

- New CLI: `tools/cbz/closed_transition_admission.py` with `--root`, `--record`, and `--evidence-dir` arguments.
- New tests: `tests/test_cbz_closed_transition_admission.py`, using real temporary Git commits and synthetic evidence.
- New plan: this file.
- The transition JSON names repository, base/candidate commit and tree, target, old/new status, source and manifest pins, and pinned report/receipt files.
- The report is expected to cover every formal-manifest target and source module. All statuses must be PASS or CORROBORATED; any unsupported, missing, failed, or empty coverage rejects the proposal. CORROBORATED rows require positive samples and remain non-proof evidence.
- Kernel receipt must bind the exact candidate, repository, manifest, toolchain, dependency revisions, registered target axiom results, negative-control outcomes, compiled inventory and hash-pinned logs.
- The helper is deliberately not connected to a transition path or workflow in this delivery.

## Implementation tasks

### Task 1: Strict evidence checker and self-tests

**Files:** Create `tools/cbz/closed_transition_admission.py`; create `tests/test_cbz_closed_transition_admission.py`.

- [x] Test-first red run confirmed import failure before helper existed (historical isolated run).
- [x] Add strict JSON parsing, safe no-symlink path handling, content hashes, exact Git HEAD/tree/ancestry checks, complete target/module coverage, exact receipt identity, control validation, log hashes, and a CLI output that never authorizes closure.
- [x] Add clean and adverse tests for empty/unsupported coverage, zero corroborated samples, stale source, mismatched receipt, weak controls, illegal transition, nonancestor base, duplicate keys, symlink evidence, wrong tree, inconsistent status counts, missing target coverage, altered logs, and empty kernel negative-control result.
- [x] Run the focused test file normally and with Python optimization; retain full output and exit codes in the task record.

### Task 2: Source-bound proposal review

- [ ] Publish on a new branch from exact Main base `a94c8af2182dfccc5549ae92b158b405f4c5de4c`; re-read each file and resulting commit/tree identity.
- [ ] Request independent current-source review from existing Codex and Claude project contributors. Responses are evidence, not a substitute for actual tests or policy gates.
- [ ] Record exact PR/head/check results and residual requirements; do not merge as part of this slice.

## Verification commands

Run from the repository root:

```sh
python3 -B -S -m unittest discover -s tests -p 'test_cbz_closed_transition_admission.py' -v
python3 -B -O -S -m unittest discover -s tests -p 'test_cbz_closed_transition_admission.py' -v
```

These synthetic tests qualify only local behavior of this component. No actual CLOSED-transition candidate, production G12 report, exact candidate kernel receipt, hosted end-to-end run, G0–G11 binding, or independent review is supplied by the fixtures.

## Remaining obligations after this component

1. Independent adversarial review by existing Codex and Claude contributors.
2. Actual candidate-state invocation with current, hosted, source-bound G12 and kernel evidence and verified artifact origin.
3. Integration into the actual CLOSED transition route only after exact workflow/source ownership and required gate bindings are established.
4. The broad empirical fuzzing harness, dynamic semantic federation crawler, GOVERNANCE documentation and explicit G0–G11 binding.
5. Full active-repository coverage and one same-pass final G0–G11 run for CBZ-0.


## Exact-head review correction — 2026-12-14

A review at head `cf835091f28b8743e8a3c0c06363650e1598351e` reproduced a false positive: an untracked source module and worktree-only manifest/report row could receive `EVIDENCE_COMPLETE_FOR_REVIEW_ONLY` while the candidate commit tree did not contain that module. The original checker read the manifest and target bytes from the mutable worktree and compared non-target module hashes only to manifest declarations. The repair binds manifest and every declared source-module digest to blobs in the candidate commit, requires the candidate worktree to be clean and identical for those files, and requires explicit empty `unregistered_theorems` output. New adverse tests cover a dirty worktree, a non-target source hash that disagrees with the candidate blob, and an omitted unregistered-theorem field. This remains a local review helper, not a certifying auditor or transition gate.

## Receipt review correction — 2026-12-15

At head `7468aaa88dd8addea1e3ad42f68c11aa38c32704`, an adverse
synthetic receipt with `sorryAx`, an empty compiled inventory and
`EXECUTION_FAILED` controls still received the review-only positive result.
The repair checks the existing formal gate's approved axiom set, exact
negative-control outcomes and compiled inventory coverage. Git identity
commands also discard ambient Git overrides and replacement objects.
The new adverse fixtures cover forbidden axioms, failed controls, missing
inventory, inventory/target axiom disagreement and Git environment redirection.
The receipt and log hashes still do not authenticate their origin or establish
that Lean ran; hosted provenance and independent review remain required.

## G12 control coverage correction — 2026-12-15

At head `087f597226f8a9fd8d2dcfc338660c3544f72bdd`, a synthetic report replaced the manifest's `false_bound` control with an invented failing statement control for the same target. The checker returned the review-only positive decision. The new check requires the complete declared control name set and requires each reported control to be a failing statement bound to a registered theorem in its declared source module. Non-statement and inapplicable controls hold this component for review. This is a conservative local policy and may require separate handling for such controls before a real candidate can qualify.

The invented-control regression failed on the original source. After repair, the focused suite passed 30/30 in normal and optimized Python. The tests use synthetic evidence and do not authenticate execution or establish a CLOSED transition.

## Hosted component controls

The component workflow runs the focused suite in normal and optimized
Python when the helper, tests or workflow change. It checks the checkout
identity and records the tree. Repository permissions are read-only.

For this component, G0/G5/G6 use the focused positive and adverse controls.
G8/G9/G11 require the documented scope, commands and observed results.
The other gates retain their independent requirements. This workflow does
not supply the federation run or actual transition integration.
