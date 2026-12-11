# Design review before test scoring

An independent Codex reviewer in a separate context read the frozen protocol while the experiment was being prepared. The authoring agent retained the predefined targets and budgets. The following implementation clarifications address the review.

* All deployable rankings scan until the list is exhausted, including images with nonpositive estimated gain. Only the hindsight bound can discard known non-repairs; its objective and information are different. No optimality claim attaches to the deployable packing heuristic.
* Signed gain is preview error minus fine error. Regressing the two supervision targets tests a routing choice with features and learner held fixed. Each final count must equal preview correct plus repairs minus harms.
* Bootstrap replicates resample whole batches, keep all three seeds together, and divide by the actual resampled image count. The short final batch retains its actual size.
* The error model is fitted on a calibration split. Its score is an estimated risk and has no independent probability-calibration guarantee. File-length metadata consumes four bytes for every preview.
* Publish per-image predictions, scores, outcomes and a deterministic scheduling replay. Report actual caps and costs, and keep geographic and image-level split claims separate.
