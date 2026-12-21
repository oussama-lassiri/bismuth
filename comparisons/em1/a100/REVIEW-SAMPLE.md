# Review baseline spot check

16 December, 21:39:51Z aggregate-result.json, before editing REVIEW.md.
From controls (no expected findings), flatten reviews and their findings in
file order, filter severity important. Eight purposively selected entries
of 37, zero-based. Checked against the historical source, not a rerun.

|Index|Revision|Assessment|
|---|---|---|
|0|16a31b5|Parallelism capped by batch count: plausible performance concern, not proof of a regression.|
|3|606d354|Missing full-pivot test is a coverage observation, not a reproduced bug.|
|4|606d354|Pivot handling of zero columns / NaNs needs a concrete counterexample before relabelling.|
|6|13860d6|Default line cap exceeded; explicit caps exist. Not a runtime error.|
|7|13860d6|Zero or dependent input rows can lead to division by zero in projection; check the input precondition.|
|13|a018ade|Alternating wide non-half and narrow half requests can reallocate repeatedly. Real pattern, cost unmeasured.|
|14|a018ade|Pinned allocation failure now propagates as -2. Concrete failure path, not silent corruption.|
|15|a018ade|Workspace held until release or destruction is intentional reuse, not evidence of a leak.|

Unlabelled is not synonymous with noise. No labels changed, paid evaluation
or score claim. The 24 visible cases informed the guidance; use unseen
cases for evidence of generalization.
