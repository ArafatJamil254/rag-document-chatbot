# Evaluation

28 labelled questions (14 tune + 14 holdout) on the sample documents.

Baseline (chunk 500/80, top-k 3, threshold 0.15):
- Tune recall@3 0.95, all-evidence 0.90, off-topic refusal 2/2
- Holdout recall@3 1.00, all-evidence 1.00, off-topic refusal 2/2
- False refusal 0.10 in both splits

Best measured config: top-k 5 (chunk 500/80, threshold 0.15).
Tune recall@5 1.00 and all-evidence 1.00; holdout unchanged at 1.00.
Raising the threshold worsened false refusals, so 0.15 stays.

Changed top-k from 3 to 5 based on this. Answer/citation semantic
correctness still needs human scoring with generation enabled.
