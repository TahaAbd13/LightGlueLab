# Test comparison: scene 0022

AUC and precision are percentages. Latency measures cached-feature matching only.

| Method | AUC@5 | AUC@10 | AUC@20 | Precision | Matches | Layers | Matching ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_adaptive | 29.714 | 47.785 | 64.139 | 97.349 | 172.808 | 6.199 | 11.513 |
| fixed_3 | 27.621 | 44.155 | 60.539 | 91.198 | 185.419 | 3.000 | 5.547 |
| fixed_5 | 27.558 | 44.719 | 61.448 | 96.464 | 174.112 | 5.000 | 8.753 |
| fixed_7 | 31.471 | 48.721 | 64.495 | 97.724 | 170.334 | 7.000 | 12.037 |
| fixed_9 | 30.608 | 47.861 | 63.862 | 97.521 | 175.890 | 9.000 | 15.386 |
| mlp | 30.447 | 47.919 | 63.712 | 97.583 | 174.010 | 7.972 | 16.593 |
| oracle_best | 58.860 | 72.533 | 82.314 | 94.611 | 177.258 | 5.309 | n/a |

MLP minus baseline AUC@20: -0.43 percentage points.
MLP/baseline matching latency: 1.441x.

Timing excludes image loading, extraction, feature transfer and RANSAC; it is not end-to-end latency.
Feature/MLP overhead is a separate synchronized profiling pass, not added to ordinary timing.
Width pruning is disabled for every method; original adaptive depth uses threshold 0.95.
Oracle uses live all-layer ground-truth quality, has no deployable latency, and is omitted from the latency plot.
All-layer quality is recomputed per pair to avoid mixing batched collection numerics with live single-pair inference.
Matching precision uses ground-truth symmetric epipolar error, not exact 3D correspondence labels.
Failed poses remain in AUC denominators; nonfinite error summaries are null in JSON.
GPU memory is peak PyTorch allocated memory including resident matcher/controller; it is null on CPU.
Scene 0022 was used for validation in earlier experiments in this project; this is not a previously untouched test set.
