# ForesightGlue: learned stopping for LightGlue

ForesightGlue extends [LightGlue](https://github.com/cvg/LightGlue) with a small
MLP that decides whether another pretrained Transformer layer is likely to improve
matching quality. LightGlue matches keypoints and descriptors between two images;
the controller chooses how many of its nine independent layers to execute.

Only the MLP is trained. The original LightGlue implementation and pretrained
weights remain unchanged, and standard matching is available through `LightGlue`.
The controller is experimental: compare its pose quality and matching latency
against the included baselines before drawing conclusions about improvements.

LightGlue was introduced by Philipp Lindenberger, Paul-Edouard Sarlin, and Marc
Pollefeys at ICCV 2023. See the [paper](https://arxiv.org/abs/2306.13643),
[demo notebook](demo.ipynb), and [citation](#bibtex-citation).

## Contents

- [Installation and standard matching](#installation-and-standard-matching)
- [Controller architecture and features](#controller-architecture-and-features)
- [Dataset and split protocol](#dataset-and-split-protocol)
- [Trace collection and supervision](#trace-collection-and-supervision)
- [Training and checkpoint behavior](#training-and-checkpoint-behavior)
- [CLI workflow](#cli-workflow)
- [Test comparison and metrics](#test-comparison-and-metrics)
- [Experimental results](#experimental-results)
- [LightGlue configuration](#lightglue-configuration)
- [Repository structure](#repository-structure)
- [Related tools](#related-tools), [citation](#bibtex-citation), and [license](#license)

## Installation and standard matching

Install from your checkout of this repository:

```bash
python -m pip install -e .
```

The original matcher supports pretrained SuperPoint, DISK, ALIKED, and SIFT features.
The example below uses standard LightGlue; controller training and testing follow
in the CLI workflow.

Here is a minimal script to match two images:

```python
from lightglue import LightGlue, SuperPoint, DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image, rbd

# SuperPoint+LightGlue
extractor = SuperPoint(max_num_keypoints=2048).eval().cuda()  # load the extractor
matcher = LightGlue(features='superpoint').eval().cuda()  # load the matcher

# or DISK+LightGlue, ALIKED+LightGlue or SIFT+LightGlue
extractor = DISK(max_num_keypoints=2048).eval().cuda()  # load the extractor
matcher = LightGlue(features='disk').eval().cuda()  # load the matcher

# load each image as a torch.Tensor on GPU with shape (3,H,W), normalized in [0,1]
image0 = load_image('path/to/image_0.jpg').cuda()
image1 = load_image('path/to/image_1.jpg').cuda()

# extract local features
feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
feats1 = extractor.extract(image1)

# match the features
matches01 = matcher({'image0': feats0, 'image1': feats1})
feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]  # remove batch dimension
matches = matches01['matches']  # indices with shape (K,2)
points0 = feats0['keypoints'][matches[..., 0]]  # coordinates in image #0, shape (K,2)
points1 = feats1['keypoints'][matches[..., 1]]  # coordinates in image #1, shape (K,2)
```

There is also a convenience method to match a pair of images:

```python
from lightglue import match_pair
feats0, feats1, matches01 = match_pair(extractor, matcher, image0, image1)
```

## Controller architecture and features

The MLP is `Linear(D,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,1)`.
Sigmoid converts the output logit into a probability of useful future improvement.

### Architecture of the current MLP

This diagram describes the implemented `DepthController`. The default `cheap`
mode uses D = 9.

```mermaid
flowchart TD
    A["Frozen LightGlue: output of current Transformer layer"] --> B["Extract statistics: D features per image pair"]
    B --> C["Standardize: z = (x - training mean) / training std"]
    C --> D["Linear: D → 64 neurons"]
    D --> E["ReLU"]
    E --> F["Linear: 64 → 32 neurons"]
    F --> G["ReLU"]
    G --> H["Linear: 32 → 1 logit"]
    H --> I["Sigmoid: probability p of useful future improvement"]
    I --> J{"p > threshold?"}
    J -->|Yes| K["Run next pretrained LightGlue layer"]
    J -->|No| L["Stop and return current matches"]
    K --> B
```

If your Markdown viewer does not render Mermaid, the same architecture is:

```text
Current layer statistics (9 values in cheap mode)
                       |
        Standardize using training mean/std
                       |
           Linear(9, 64) + ReLU
                       |
           Linear(64, 32) + ReLU
                       |
              Linear(32, 1)
                       |
                 Output logit
                       |
             Sigmoid (in inference)
                       |
             Continue probability p
                /              \
        p > threshold      p <= threshold
           Continue              Stop
```

There are two hidden layers (64 and 32 neurons) and one output neuron.
The default network has 2,753 trainable parameters, including biases. The same
MLP weights are reused for decisions at every layer; there are no separate
layer-specific heads. LightGlue's pretrained weights stay frozen while the MLP
is trained. The standardization statistics are saved buffers, not trainable
parameters.

The nine default inputs are: layer fraction, keypoint count in image 0, keypoint
count in image 1, confidence mean, confidence standard deviation, fraction of
high-confidence points, change in mean confidence since the previous layer,
mean matchability, and fraction of low-matchability points. These are summary
statistics, not the full keypoint descriptors.

During training, `BCEWithLogitsLoss` receives the raw logit directly. Sigmoid is
applied for inference probabilities. The decision diagram shows an eligible
stopping point: the minimum-layer setting forces continuation before that depth,
and layer nine always ends execution. Continuing passes the updated descriptors
through the next independent pretrained Transformer layer, then recomputes the
statistics for the same MLP.

| Feature mode | Inputs |
|---|---|
| `confidence` (7) | Layer fraction, two active-point counts, confidence mean/std/high fraction, and change in mean confidence |
| `cheap` (9, default) | Confidence features plus mean matchability and low-matchability fraction |
| `correspondence` (15) | Cheap features plus match count, mean score, score margin, match stability, and spatial coverage for both images |

Counts are divided by 2048. Confidence standard deviation uses the population
formula. Initial confidence change and match stability are zero. Match stability
is the Jaccard overlap of matched index pairs; coverage is occupancy of a 4x4 grid
in original image coordinates. Normalization mean/std are fitted only on training
features and saved in the controller checkpoint.

Normal inference uses the MLP after each eligible layer. It continues when the
probability exceeds the configured threshold and otherwise returns matches from
the current layer. `minimum_layers` is configurable on `ForesightLightGlue`.
There is no ground-truth pose or RANSAC in normal inference. Normal adaptive inference supports
one pair per call and eager execution. The collection-only `collect_batch` method
can process multiple equal-length pairs together. Adaptive width is off by default; optional
pruning requires a controller trained on traces collected with the same settings.
Original `LightGlue(...)` calls continue to work independently.

## Dataset and split protocol

The CLI has four commands: `prepare`, `collect`, `train`, and `test`. Collection splits
scene `0015` into image-disjoint training and validation traces. Scene `0022`
is reserved for the test comparison.

The optional scene configuration `results/foresight/splits.json` is:

```json
{"train": ["0015"], "test": ["0022"]}
```

Collection uses these defaults if `--splits` is omitted. Do not put `0015` in a
scene-level `val` list: collection creates the within-scene partition itself.

By default, `--validation-fraction 0.2` selects about 20% of unique images from
`0015` for validation, using `--split-seed 0`. The remaining images are for
training. A pair is kept only when both images belong to the same partition;
crossing pairs are dropped before feature extraction. All layer observations of
a pair stay together. This is an image fraction, not an exact fraction of pairs.
The actual pair counts and number of discarded pairs are printed and saved.

The split is deterministic for the same selected manifest, fraction, and seed,
and does not depend on worker count or batch size. Paths are resolved when
checking image identity. If too few pairs survive in either partition, collection
fails with a clear message; it does not silently allow overlapping images.
Remove `--limit-per-scene` for the full split, or adjust the fraction/seed.

Both train and validation still depict the same scene. This is an image-disjoint
validation protocol, not a scene-disjoint one. Test scene `0022` does not affect
normalization, optimizer updates, stopping, or checkpoint selection.

## Trace collection and supervision

`prepare` converts the local MegaDepth-1500 `pairs.txt` and `views.txt` into a
JSONL manifest. Each pair has image paths, a scene ID, camera intrinsics, image
sizes, and a relative camera transform. World-to-camera poses are converted using
`T_0to1 = T1 @ inverse(T0)`. The converter is for this local export, not the full
MegaDepth NPZ format.

`collect` extracts keypoints and descriptors, then runs all nine pretrained
Transformer layers in their original order. Each layer uses its own pretrained
assignment head. The weights are frozen; this is not a recurrent-first-layer
experiment. Positional encodings are calculated once and reused appropriately.

Offline RANSAC estimates an essential matrix and recovers a relative pose from
each layer's matches. It is compared with the dataset pose. The larger of the
rotation and sign-invariant translation-direction errors is `e`, in degrees.
Quality is `Q = exp(-e / tau)`, with `tau=10` by default. A pose-estimation failure
has quality zero. This geometry code remains necessary for supervision, for both training-label collection and test comparisons. Depth maps are not needed.

For each of the first eight layers, the label is:

```text
1 (continue): any later layer improves Q by more than improvement_threshold
0 (stop):     no later layer improves Q by that amount
```

The default improvement threshold is 0.01. Layer nine has no subsequent decision.
An optional cost weight penalizes the gain by the number of additional layers.
`--target confidence` instead uses future mean accepted matching scores as a proxy;
`--target geometry` is the default intended supervision.

Traces contain per-layer features, qualities, labels, geometric metrics, cached
keypoints/descriptors, and image/model fingerprints. They are observations, not
trained weights. `metadata.json` lists the pairs belonging to the current run.
Collection rebuilds this index and overwrites selected pair files when reusing a
folder; unrelated or unlisted files are left alone. Interrupted collection must
be rerun: training requires metadata with status `complete`.

### Collection performance and output layout

```text
results/foresight/traces/
├── metadata.json
├── splits.json
├── train/        # Selected pairs from 0015
├── val/          # Other, image-disjoint pairs from 0015
└── test/         # Pairs from 0022
```

`traces/splits.json` is generated automatically. It lists pair IDs, the scene
configuration, image split seed/fraction, and discarded pair IDs. It is different
from the optional scene configuration `results/foresight/splits.json`.
Training checks the generated split against cache metadata and rejects overlapping
pair IDs or image paths. The cache root is passed to `--cache`, not `train/` or
`val/` individually. Old unlisted files in reused directories are ignored.

Collection optimizations:

- `--batch-size 4`: up to four pairs per collection batch. Pairs with identical
  keypoint counts in both images share Transformer calls. No padding, truncation,
  or cross-pair attention is introduced. Assignments and statistics remain per pair.
- `--feature-cache-size 128`: an in-memory CPU LRU cache stores detections,
  descriptors, and hashes for repeated images, avoiding repeated extraction.
  It resets on each collection run; zero disables this cross-batch cache.
- `--io-workers 2`: image loading/hashing runs in a thread pool. Feature extraction
  stays in the main process and uses the original per-image resize/coordinate path.
- `--geometry-workers 2`: CPU processes estimate poses, construct labels, and save
  traces while the main process prepares the next GPU work. Workers use `spawn`,
  do not load GPU models, and use one CPU thread each. Each pose estimate has the
  same configured seed. Setting either worker count to zero uses its serial path.
- Pending geometry jobs are bounded to twice the collection batch size, preventing
  an unbounded queue of descriptors. Metadata becomes `complete` only after every
  worker succeeds. Worker failures propagate and leave an incomplete cache.

`--threads` controls PyTorch threads in the main process; it is distinct from
worker counts. Larger batches use more GPU memory. With unequal keypoint counts,
empty detections, or adaptive width enabled, some or all matching runs remain
single-pair. Feature extraction itself is not batched because the existing
extractors require single-image extraction and can produce different keypoint
counts. Small floating-point differences are possible for batched kernels.

These are implemented optimizations, not a measured speedup claim. Start with
batch size 4 and reduce it if GPU memory is insufficient. A serial reference
configuration is `--batch-size 1 --io-workers 0 --geometry-workers 0`.

## Training and checkpoint behavior

Only the MLP is optimized, using AdamW and binary cross-entropy with logits.
Feature normalization uses training traces only. After each epoch the controller
is measured on the separate validation traces; the best unweighted validation
BCE checkpoint from epochs 2 onward is saved. Epoch 1 trains and logs normally,
but is excluded from checkpoint selection and patience. At least two epochs are
required. `--patience 10` stops after ten consecutive eligible non-improvements;
`--patience 0` disables early stopping while retaining best-checkpoint selection.

`--verbose` prints training loss/classification metrics, validation loss,
validation accuracy/F1/false-negative rate, best epoch, and patience. All
classification metrics are saved in `training.json`. These are layer-decision
metrics, not matching accuracy or held-out test results.

Training overwrites `controller.pt` and `training.json` in the requested output
directory and leaves unrelated files alone. The checkpoint includes the chosen
epoch, feature normalization, model configuration, and the exact trace split.
Test traces are not opened by training. Existing unsplit caches still support the
previous training-only workflow when supplied their scene split explicitly; they
do not gain validation partitions automatically. Recollect to use the new split.

## CLI workflow

Run from the repository root in your Python environment after installing the
package with `python -m pip install -e .`. The MegaDepth-1500 export must already
exist under `data/megadepth1500/`, including `pairs.txt`, `views.txt`, and the
referenced images. The `prepare` command converts this export; it does not
download the dataset. Model initialization may download pretrained weights.

Prepare the manifest only if needed:

```bash
python -m experiments.foresight prepare \
  --root data/megadepth1500 \
  --output results/foresight/pairs.jsonl
```

Collect the partitioned traces:

```bash
python -m experiments.foresight collect \
  --manifest results/foresight/pairs.jsonl \
  --output results/foresight/traces \
  --validation-fraction 0.2 \
  --split-seed 0 \
  --batch-size 4 \
  --io-workers 2 \
  --geometry-workers 2 \
  --feature-cache-size 128 \
  --device cuda \
  --threads 4
```

For custom train/test scene assignments, add
`--splits results/foresight/splits.json` to collection. The default is already
train/validation from `0015` and test from `0022`.

Train using the generated pair split:

```bash
python -m experiments.foresight train \
  --cache results/foresight/traces \
  --output results/foresight/controller \
  --feature-mode cheap \
  --target geometry \
  --improvement-threshold 0.01 \
  --epochs 100 \
  --patience 10 \
  --device cuda \
  --verbose
```

Training automatically reads `results/foresight/traces/splits.json`. An explicitly
supplied scene split must match the collection scene settings; it cannot override
the train/validation pair assignments. Use `--device cpu` if needed.

To run the regression tests for batching parity, image separation, normalization,
and evaluation, install pytest and run:

```bash
python -m pip install pytest
python -m pytest tests/test_foresight.py tests/test_foresight_evaluate.py -q
```

Scene `0022` was used for validation in earlier experiments. Reserving it now
does not turn it into a previously untouched research test set.

## Test comparison and metrics

After collecting the partitioned cache and training a controller, run:

```bash
python -m experiments.foresight test \
  --cache results/foresight/traces \
  --checkpoint results/foresight/controller/controller.pt \
  --output results/foresight/test \
  --scene 0022 \
  --device cuda \
  --repeats 3 \
  --warmup 1
```

The command selects only `test` pair IDs from `traces/splits.json`, further
restricted to scene `0022`. It verifies that the checkpoint records the same
split, cache metadata fingerprint, and collection configuration. Training and
validation scenes cannot be selected as test scenes. Legacy checkpoints without
the generated pair split are rejected; use the matching partitioned cache and
retrain with the current training command. Test evaluation never updates weights
or selects a checkpoint.

Comparisons use identical cached keypoints/descriptors for every method:

- Original pretrained LightGlue with adaptive depth threshold 0.95.
- Original pretrained LightGlue at fixed depths 3, 5, 7, and 9.
- The trained MLP controller, using its saved probability threshold.
- An oracle choosing the earliest layer with maximum geometric quality among all
  nine layers. The oracle uses ground truth and is not an executable stopping policy.

This comparison requires nine layers and disabled adaptive width for all methods.
Pruned caches are rejected rather than mixing different pruning trajectories.
`--minimum-layers` optionally sets the MLP's minimum depth (default 1); it does not
change the original baseline or oracle. Fix it before examining test results.

All-layer geometry is recomputed from single-pair inference on the test device,
using the cached keypoints/descriptors and collection's RANSAC seed. This avoids
mixing live predictions with potentially different floating-point results from
batched trace collection. These extra passes are excluded from matching latency.

Measurements include pose AUC@5/10/20, epipolar precision, correspondence/correct
match counts, rotation/translation errors, executed layers, premature-stop rate,
matching latency, separately profiled MLP/feature overhead, and peak GPU allocation.
Pose failures remain in AUC denominators. JSON uses null for nonfinite errors and
unavailable values. AUC is normalized to 0–1 in JSON and shown as percentages in
the Markdown report and plots.

Timing uses warmups and repeated synchronized calls with randomized method order.
It excludes image loading, feature extraction, transfer of cached inputs, RANSAC,
and the oracle's full-depth scan: this is matching latency, not end-to-end latency.
Profiling overhead is measured in a separate synchronized pass. The oracle has no
reported latency and appears only in the depth-versus-quality plot. CPU runs
report null GPU memory. GPU memory means PyTorch allocated memory including the
resident matcher/controller, not total device usage.

Outputs in `results/foresight/test/`:

- `summary.json`: configuration, provenance, aggregate metrics, and run status.
- `pairs.json`: per-pair/per-method metrics, timing means and standard deviations.
- `REPORT.md`: comparison table and MLP-minus-baseline accuracy/latency differences.
- `tradeoffs.png` and `tradeoffs.pdf`: pose AUC@20 versus latency and mean depth.

The command overwrites these generated files when rerun in the same output
folder, preserving unrelated files. `summary.json` starts as `running` and becomes
`complete` only after every test pair and output artifact finishes. After a failed
run, old report/plot files may remain; use the summary status to identify a
completed run. Use a different output folder to retain previous measurements.

Test source covers split/checkpoint leakage, fixed-depth configuration restoration,
failed-pose AUC, and report generation with synthetic models.

## Experimental results

The following saved run compares the controller on **900 image pairs from
MegaDepth scene 0022**, using cached SuperPoint features and CUDA. Timing uses
one warmup and three measured repetitions per method. All methods use identical
cached inputs and disabled width pruning.

![ForesightGlue pose quality versus matching latency and executed depth](assets/foresight_tradeoffs.png)

[Download the plot as PDF](assets/foresight_tradeoffs.pdf) ·
[Full comparison report](assets/foresight_REPORT.md) ·
[Configuration and aggregate results](assets/foresight_summary.json)

| Method | Pose AUC@20 (%) ↑ | Mean layers | Matching time (ms) ↓ |
|---|---:|---:|---:|
| Original adaptive LightGlue | 64.14 | 6.20 | 11.51 |
| Fixed 3 layers | 60.54 | 3.00 | 5.55 |
| Fixed 5 layers | 61.45 | 5.00 | 8.75 |
| Fixed 7 layers | 64.50 | 7.00 | 12.04 |
| Fixed 9 layers | 63.86 | 9.00 | 15.39 |
| Learned MLP controller | 63.71 | 7.97 | 16.59 |
| Ground-truth oracle | 82.31 | 5.31 | Not applicable |

**This run does not show an advantage for the learned controller:** its AUC@20
is 0.43 percentage points below original adaptive LightGlue, and its matching
latency is 1.44 times as high. The oracle selects the best layer using ground
truth and is a reference for available layer quality, not a deployable method.

Latency excludes image loading, feature extraction, input transfer, and RANSAC;
it is not end-to-end runtime. These are results from one saved run, not a claim
of statistical significance or performance on other hardware. Scene 0022 was
used for validation in earlier experiments, so it is not a previously untouched
test set. The copied assets preserve this run; rerunning evaluation does not
automatically update them.

## LightGlue configuration

These settings describe the original matcher. The controller comparison requires
nine layers, disabled width pruning, and eager execution as described above.

<details>
<summary>[Detail of all parameters - click to expand]</summary>

- ```n_layers```: Number of stacked self+cross attention layers. Reduce this value for faster inference at the cost of accuracy (continuous red line in the plot above). Default: 9 (all layers).
- ```flash```: Enable FlashAttention. Significantly increases the speed and reduces the memory consumption without any impact on accuracy. Default: True (LightGlue automatically detects if FlashAttention is available).
- ```mp```: Enable mixed precision inference. Default: False (off)
- ```depth_confidence```: Controls the early stopping. A lower values stops more often at earlier layers. Default: 0.95, disable with -1.
- ```width_confidence```: Controls the iterative point pruning. A lower value prunes more points earlier. Default: 0.99, disable with -1.
- ```filter_threshold```: Match confidence. Increase this value to obtain less, but stronger matches. Default: 0.1

</details>

The default values give a good trade-off between speed and accuracy. To maximize the accuracy, use all keypoints and disable the adaptive mechanisms:
```python
extractor = SuperPoint(max_num_keypoints=None)
matcher = LightGlue(features='superpoint', depth_confidence=-1, width_confidence=-1)
```

To increase the speed with a small drop of accuracy, decrease the number of keypoints and lower the adaptive thresholds:
```python
extractor = SuperPoint(max_num_keypoints=1024)
matcher = LightGlue(features='superpoint', depth_confidence=0.9, width_confidence=0.95)
```

The maximum speed is obtained with a combination of:
- [FlashAttention](https://arxiv.org/abs/2205.14135): automatically used when ```torch >= 2.0``` or if [installed from source](https://github.com/HazyResearch/flash-attention#installation-and-features).
- PyTorch compilation, available when ```torch >= 2.0```:
```python
matcher = matcher.eval().cuda()
matcher.compile(mode='reduce-overhead')
```
For inputs with fewer than 1536 keypoints (determined experimentally), this compiles LightGlue but disables point pruning (large overhead). For larger input sizes, it automatically falls backs to eager mode with point pruning. Adaptive depths is supported for any input size.

### Original LightGlue benchmarks


These published figures describe upstream LightGlue, not the learned controller.

<p align="center">
  <a><img src="assets/benchmark.png" alt="Logo" width=80%></a>
  <br>
  <em>Benchmark results on GPU (RTX 3080). With compilation and adaptivity, LightGlue runs at 150 FPS @ 1024 keypoints and 50 FPS @ 4096 keypoints per image. This is a 4-10x speedup over SuperGlue. </em>
</p>

<p align="center">
  <a><img src="assets/benchmark_cpu.png" alt="Logo" width=80%></a>
  <br>
  <em>Benchmark results on CPU (Intel i7 10700K). LightGlue runs at 20 FPS @ 512 keypoints. </em>
</p>

Obtain the same plots for your setup using our [benchmark script](benchmark.py):
```
python benchmark.py [--device cuda] [--add_superglue] [--num_keypoints 512 1024 2048 4096] [--compile]
```

<details>
<summary>[Performance tip - click to expand]</summary>

Note: **Point pruning** introduces an overhead that sometimes outweighs its benefits.
Point pruning is thus enabled only when the there are more than N keypoints in an image, where N is hardware-dependent.
We provide defaults optimized for current hardware (RTX 30xx GPUs).
We suggest running the benchmark script and adjusting the thresholds for your hardware by updating `LightGlue.pruning_keypoint_thresholds['cuda']`.

</details>

## Repository structure

| File | Purpose |
|---|---|
| `lightglue/depth_controller.py` | Statistical features, training targets, normalization, and MLP |
| `lightglue/foresight.py` | Frozen LightGlue wrapper for trace collection and adaptive inference |
| `experiments/foresight.py` | Prepare/collect/train/test CLI |
| `experiments/foresight_data.py` | Manifest conversion, split checks, image extraction, and model fingerprints |
| `experiments/foresight_geometry.py` | Offline pose quality needed to generate training labels |
| `experiments/foresight_collect.py` | Partitioned, batched trace collection with CPU workers |
| `experiments/foresight_splits.py` | Image partitioning and trace-split leakage checks |
| `experiments/foresight_train.py` | Train the MLP and choose a validation checkpoint after epoch 1 |
| `experiments/foresight_evaluate.py` | Reserved-test comparisons, synchronized timing, and plots |
| `tests/test_foresight.py` | Feature, split, batching, and training regression tests |
| `tests/test_foresight_evaluate.py` | Test selection, metrics, configuration restoration, and synthetic reporting tests |

The original `lightglue/lightglue.py` and pretrained weights remain unchanged.
Existing datasets, traces, and checkpoints are preserved. Existing reports retain
their historical protocol; changing a split does not rewrite earlier experiments.

## Related tools

- [Glue Factory](https://github.com/cvg/glue-factory/): train the full LightGlue matcher and evaluate on HPatches or MegaDepth. This repository trains only the stopping controller.
- [hloc - the visual localization toolbox](https://github.com/cvg/Hierarchical-Localization/): run LightGlue for Structure-from-Motion and visual localization.
- [LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX): export LightGlue to the Open Neural Network Exchange (ONNX) format with support for TensorRT and OpenVINO.
- [Image Matching WebUI](https://github.com/Vincentqyw/image-matching-webui): a web GUI to easily compare different matchers, including LightGlue.
- [kornia](https://kornia.readthedocs.io) now exposes LightGlue via the interfaces [`LightGlue`](https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.LightGlue) and [`LightGlueMatcher`](https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.LightGlueMatcher).

## BibTeX citation
If you use any ideas from the paper or code from this repo, please consider citing:

```txt
@inproceedings{lindenberger2023lightglue,
  author    = {Philipp Lindenberger and
               Paul-Edouard Sarlin and
               Marc Pollefeys},
  title     = {{LightGlue: Local Feature Matching at Light Speed}},
  booktitle = {ICCV},
  year      = {2023}
}
```


## License
The pre-trained weights of LightGlue and the code provided in this repository are released under the [Apache-2.0 license](./LICENSE). [DISK](https://github.com/cvlab-epfl/disk) follows this license as well but SuperPoint follows [a different, restrictive license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) (this includes its pre-trained weights and its [inference file](./lightglue/superpoint.py)). [ALIKED](https://github.com/Shiaoming/ALIKED) was published under a BSD-3-Clause license.
