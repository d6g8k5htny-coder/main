# G12 rational interval backend for exp/log

## Intent
Extend the existing exact-arithmetic Lean statement falsifier to a narrow, source-backed subset of `Real.exp` and `Real.log` expressions already identified as unsupported in the registered Math census. This is engineering coverage for empirical falsification, never a theorem proof or replacement for the kernel.

## Scope
- Add exact rational enclosures for `exp(q)` and `log(q)` using only Python integers and `Fraction`, with explicit range, precision, and size caps.
- Propagate interval enclosures through the supported field arithmetic and comparisons.
- Return a bounded corroboration when sampled inputs are conclusively evaluated; return an interval-certified counterexample only when the enclosure proves the proposition false; otherwise fail closed as `UNSUPPORTED`.
- Keep nonpositive log inputs, unsupported transcendental functions, unresolved interval comparisons, and out-of-cap values fail closed.
- Add adversarial self-tests, a truthful GOVERNANCE/TOOLING entry, and explicit G12 boundary language.

## Approaches
1. Use binary floating point: rejected by Layer A.
2. Implement exact rational interval arithmetic for exp/log with simple series and certified remainders: selected because the existing harness and claims use rational inputs and it can produce independently checkable bounds.
3. Expand to sin/cos/arbitrary real functions: deferred because this would widen mathematical assumptions and is unnecessary to close the recorded exp/log gap.

## Implementation sequence
1. Add tests for interval enclosure containment, positive/negative exp, log range reduction, invalid log domain, interval propagation, ambiguous comparisons, and mutation-class separation. A first test exposed that comparison edits under nested implications can survive; they are candidates rather than independently false controls.
2. Implement capped rational interval primitives and integrate only `Real.exp`/`Real.log` plus supported field arithmetic; keep other transcendental/domain cases fail-closed.
3. Exact interval tests pass. The initial 88/88 suite and 59-target package result are retained as historical only because the mutation expectation misclassified context-dependent candidates. A repaired suite adds a nested-implication survivor control and an independently false `0 = 1` control; repaired counts are recorded after the final exact-tree run.
4. Updated GOVERNANCE.md and TOOLING.md with exact scope, caps, mathematics, truthful executor attribution, and G0-G11 boundary; unsupported census rows remain explicit.
5. Bound the exact candidate commit/tree and post-commit run attempts in registered evidence. One Git publication attempt failed before authentication; no retry or alternate executor was used. Remote review remains an honest capability handoff. This is G12 engineering evidence only.
