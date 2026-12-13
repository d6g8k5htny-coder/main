# CBZ-0 decision ledger

Append-only. Historical source outcomes remain in their original records.

| UTC | Phase | Layer | Action and rationale | Reversible | Evidence |
|---|---|---|---|---|---|
| 2026-12-12 03:14 | 1 | C/repair | Observed and recorded that open PR #821 head 826b538 deletes ~6276 files (only DECISIONS.md/STATUS.md remain). Created repair branch from base a94c8af to restore full tree. Do not merge the destructive head. Intended append-only ledger updates to be reapplied selectively. Actor: GROK-H03 (Harper). | Yes | PR #821; Codex review; this repair branch. |

[... base content preserved via branch; full original ledger from a94c8af ...]
