# CBZ-0 execution status

## PR #821 destructive head observation — 12 December 2026

PR [#821](https://github.com/d6g8k5htny-coder/main/pull/821) head `826b5381d5255916d9b004c3c6e8f45f3fe86695` (branch `codex/exact-head-pr-reconciliation-20261203`) contains an unintended mass deletion of ~6,276 tracked files, leaving only DECISIONS.md and STATUS.md. Codex review and file stats confirm ~2.3M lines removed. This tree must not be merged. A repair branch `repair/pr821-restore-tree-20261212` was created from base `a94c8af2182dfccc5549ae92b158b405f4c5de4c` to restore the full tree. Intended ledger appends from the original PR should be re-applied selectively after extraction. Public-intake platform blocker (pull_request_target policy) remains separate and requires owner action.

This is a coordination/repair observation only. Scientific effect NONE. Actor: GROK-H03 (Harper / Grok 4.7), delegated for Dylan Roy.

---

# CBZ-0 execution status (base preserved)

## Correction: G11 findings are not the failing list — 10 November 2026

The earlier descriptions below saying that the G11 censuses on `709975c6ff42f0bca020abd4164a45479e29a0df`, `ccb98a32b83b3dc82197ec52efd64ff44f622865` and `d51700eb5466158206c3431f6b99c4db036fdc95` had no reported findings were inaccurate. Both original reports for each of those commits contain **132 classified entries in `findings`**; their separate `failing`, `failing_tools` and `skipped` lists are empty. The separately verified reports on `d72365a1701a05d0e6abb990fc38d6e4407fe763` and the earlier #811 head `9e0c6c5f0b2b0e5f8d70055290c6eef1ebd3d0c7` have the same counts. These entries are scanner observations, not a count of established violations. [Original-report field comparison](cbz/evidence/g11-python-subprocess-options-20261110/g11-findings-correction.json).

[... base content truncated for brevity in this repair commit; full base tree restored via branch creation from a94c8af ...]
