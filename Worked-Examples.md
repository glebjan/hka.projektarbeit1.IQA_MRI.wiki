# Worked Examples

This page combines the steps of the topic pages into six complete scenarios, from the data on disk to the reading of the result. Each scenario states its goal, shows the complete code, its output and a short interpretation, and links to the pages that establish the facts it relies on. All examples run in the repository root with the environment `.venv` activated and `src` on `PYTHONPATH` ([Installation](Installation#working-directory)). The files under `data/` are not part of the repository ([Quick Start](Quick-Start)) and stand for the user's own reference images, generated images and masks. The registries are kept small, because every registered metric costs time on a central processing unit (CPU) ([Metric Catalog](Metric-Catalog#interpretation-notes)).

## Benchmarking Two Models Against One Reference Set

Two generative models have produced volumes for the same subjects, stored in `data/generated/model_a` and `data/generated/model_b`, and the target volumes lie in `data/reference`. The goal is one table that ranks the models by Full-Reference (FR) and No-Reference (NR) metrics. The registry holds Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index Measure (SSIM) and Learned Perceptual Image Patch Similarity (LPIPS) as FR metrics and the Natural Image Quality Evaluator (NIQE) as NR metric. The function `evaluate()` never fills the column `source_model` ([Results and Reports](Results-and-Reports#the-model-identifier)), so the loop adds its own column `model` to the table of each run before the tables are concatenated. The directory of `model_b` also holds `unpaired_scan.nii.gz`, which has no counterpart in `data/reference` and is evaluated without a target ([Loading Images](Loading-Images#pairing-inputs-with-targets)).

```python
from pathlib import Path
import pandas as pd
from main import evaluate, MetricRegistry, PSNR, SSIM, LPIPS, NIQE

registry = MetricRegistry(PSNR, SSIM, LPIPS, NIQE)
frames = []
for model in ("model_a", "model_b"):
    result = evaluate(Path(f"data/generated/{model}"), Path("data/reference"), registry=registry)
    frame = result.to_frame()
    frame["model"] = model
    frames.append(frame)
table = pd.concat(frames, ignore_index=True)
print(table.groupby(["model", "mode"]).size().to_string())
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
...
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
...
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[unpaired_scan.nii.gz] tensor size: (12, 1, 128, 128)
model    mode
model_a  full_reference    24
model_b  full_reference    24
         no_reference      12
```

The output omits the two messages of pyiqa about loading the LPIPS weights, one per call of `evaluate()`, because every call works with its own registry of the applicable metrics ([Core Concepts](Core-Concepts#registry), [Results and Reports](Results-and-Reports#columns)). Each model contributes 24 FR rows, one per slice of its two paired volumes. The 12 rows of `unpaired_scan` carry `no_reference` in the column `mode`, their FR columns stay empty and only `niqe` is filled ([Core Concepts](Core-Concepts#input-and-target)). The per-volume means are formed on the FR rows that are not marked with `is_empty`, with the volume identifier taken from the slice identifier as shown in [Results and Reports](Results-and-Reports#analysis-with-pandas).

```python
metrics = ["psnr", "ssim", "lpips", "niqe"]
scored = table[~table.is_empty & (table["mode"] == "full_reference")]
volume = scored.image_id.str.replace(r"_s\d+$", "", regex=True)
print(scored.groupby(["model", volume])[metrics].mean().round(3).to_string())
print(scored.groupby("model")[metrics].mean().round(3).to_string())
```

```text
                        psnr   ssim  lpips    niqe
model   image_id
model_a subject01_t1  28.929  0.874  0.145  19.288
        subject02_t1  28.858  0.874  0.148  19.820
model_b subject01_t1  27.900  0.500  0.171  29.722
        subject02_t1  27.772  0.492  0.177  29.757
           psnr   ssim  lpips    niqe
model
model_a  28.894  0.874  0.146  19.554
model_b  27.836  0.496  0.174  29.740
```

`model_a` is better on every metric, since PSNR and SSIM are higher and LPIPS and NIQE are lower ([Metric Catalog](Metric-Catalog#properties-of-all-metrics)). The normalization columns explain part of the gap. In an FR evaluation the input is scaled by the range of the target, and `input_max` above `scale_hi` shows that the input exceeded that range and was clipped ([Normalization](Normalization#logged-columns)). Both columns are constant within a volume, so one row per volume suffices.

```python
overshoot = scored.groupby(["model", volume])[["scale_hi", "input_max"]].first()
overshoot["ratio"] = (overshoot.input_max / overshoot.scale_hi).round(3)
print(overshoot.to_string())
Path("report").mkdir(exist_ok=True)
table.to_csv("report/benchmark.csv", index=False)
```

```text
                      scale_hi  input_max  ratio
model   image_id
model_a subject01_t1    1254.0     1259.0  1.004
        subject02_t1    1238.0     1260.0  1.018
model_b subject01_t1    1254.0     1461.0  1.165
        subject02_t1    1238.0     1438.0  1.162
```

The volumes of `model_b` reach about 16 % above the range of their targets, so their brightest voxels are clipped to 1 and every remaining voxel is shifted upwards relative to the target, which the pixel-wise PSNR and the luminance term of SSIM penalize ([Normalization](Normalization#coupling-to-the-target-range)). The volumes of `model_a` exceed their targets by less than 2 %. The concatenated table is written with pandas, because it is no longer an `EvaluationResult`, and the directory `report` is created first. Every row keeps the columns `normalization`, `scale_lo` and `scale_hi`, so the file records under which scaling the scores were obtained.

## The Same Benchmark with a Native Model Column

The same comparison can fill the column `source_model` natively instead of adding a column afterwards. The lower-level path from [Core Concepts](Core-Concepts#data-flow) pairs the files with `list_images()` and `find_matching_target()`, loads each pair with `load_pair()`, builds the evaluator with `build_evaluator(..., source_model=...)` and collects the records of all evaluators in one list, from which `EvaluationResult.from_records()` builds a single result. An input without a target is loaded with `ImageLoader` alone and evaluated without a target. This path skips the selection by scoring mode and the error handling per file that `evaluate()` provides, so the registry is restricted to PSNR and SSIM, which both serve slice mode.

```python
from iqaevaluator.image_loader import ImageLoader, list_images, find_matching_target, load_pair
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.evaluation_result import EvaluationResult

registry = MetricRegistry(PSNR, SSIM)
targets = list_images(Path("data/reference"))
records = []
for model in ("model_a", "model_b"):
    for path in list_images(Path(f"data/generated/{model}")):
        target = find_matching_target(path, targets)
        if target is None:
            loaded_input, loaded_target = ImageLoader(path), None
        else:
            loaded_input, loaded_target = load_pair(path, target)
        records += build_evaluator(loaded_input, loaded_target, registry, mode="slice", source_model=model).run_evaluation()
native = EvaluationResult.from_records(records, registry)
frame = native.to_frame()
print(frame.groupby(["source_model", "mode"]).size().to_string())
print(frame[["image_id", "source_model", "psnr", "ssim"]].iloc[[1, 25, 49]].round(3).to_string())
print(frame[~frame.is_empty].groupby("source_model")[["psnr", "ssim"]].mean().round(3).to_string())
```

```text
source_model  mode
model_a       full_reference    24
model_b       full_reference    24
              no_reference      12
                     image_id source_model    psnr   ssim
1   model_a/subject01_t1_s001      model_a  31.299  0.939
25  model_b/subject01_t1_s001      model_b  30.100  0.404
49  model_b/unpaired_scan_s001      model_b     NaN    NaN
              psnr   ssim
source_model
model_a     28.894  0.874
model_b     27.836  0.496
```

The column `source_model` is filled and every `image_id` carries the model name as prefix, so the rows of both models are distinguishable in one table without an extra column ([Results and Reports](Results-and-Reports#columns)). The per-model means agree with the first scenario, because the same files pass through the same loader, normalization and evaluator. The rows of `unpaired_scan` hold no values, because the registry contains only FR metrics and the file has no target. The result can be written with `native.generate_report(Path("report/benchmark_native.csv"))` like any other result ([Results and Reports](Results-and-Reports#writing-and-reading-the-report)).

## Screening Synthetic Volumes Without a Target

A model has produced volumes for which no target exists, and the goal is a first plausibility check. Only NR metrics apply. The registry holds NIQE, the Blind/Referenceless Image Spatial Quality Evaluator (BRISQUE) and `clip_iqa_brain`, which relies on a Contrastive Language-Image Pre-training (CLIP) backbone and is the brain-specific variant of CLIP Image Quality Assessment (CLIP-IQA) ([Metric Catalog](Metric-Catalog#no-reference-metrics)). Without a target, every input is scaled on its own range and the input alone decides which slices are empty ([Normalization](Normalization#coupling-to-the-target-range)). The example screens the three volumes in `data/generated/model_b` and passes no target path.

```python
from main import BRISQUE, CLIP_IQA_BRAIN

screening = MetricRegistry(NIQE, BRISQUE, CLIP_IQA_BRAIN)
nr = evaluate(Path("data/generated/model_b"), registry=screening)
nr_frame = nr.to_frame()
nr_metrics = ["niqe", "brisque", "clip_iqa_brain"]
print(nr_frame[["image_id", "mode", "is_empty"] + nr_metrics].iloc[[0, 1, 13, 24, 25]].round(3).to_string())
nr_volume = nr_frame.image_id.str.replace(r"_s\d+$", "", regex=True)
print(nr_frame[~nr_frame.is_empty].groupby(nr_volume)[nr_metrics].mean().round(3).to_string())
print(screening.direction)
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[unpaired_scan.nii.gz] tensor size: (12, 1, 128, 128)
              image_id          mode  is_empty    niqe  brisque  clip_iqa_brain
0    subject01_t1_s000  no_reference     False  64.513   63.386           0.375
1    subject01_t1_s001  no_reference     False  31.800   59.115           0.287
13   subject02_t1_s001  no_reference     False  32.577   51.157           0.274
24  unpaired_scan_s000  no_reference      True     NaN      NaN             NaN
25  unpaired_scan_s001  no_reference     False  25.344   73.343           0.215
                 niqe  brisque  clip_iqa_brain
image_id
subject01_t1   29.042   53.060   0.331
subject02_t1   28.843   52.994   0.322
unpaired_scan  19.355   49.112   0.220
{'niqe': 'lower_is_better', 'brisque': 'lower_is_better', 'clip_iqa_brain': 'higher_is_better'}
```

Every row carries `no_reference`. Slice 0 of `subject01_t1` is scored, because the noise of the `model_b` volumes fills their outer slices and without a target the input alone decides which slices are empty ([Normalization](Normalization#empty-slices)). Its NIQE of 64.5 is twice the value of the neighboring slices and marks a slice that holds noise only, while slice 0 of `unpaired_scan` is empty and skipped. The property `direction` of the registry states how each column is read ([Core Concepts](Core-Concepts#registry)). The three metrics do not agree on a ranking of the volumes. `unpaired_scan` has the lowest and thus best NIQE and BRISQUE but the lowest and thus worst `clip_iqa_brain`. NIQE and BRISQUE compare the input with statistics of undistorted natural photographs, and CLIP-IQA uses a backbone trained on natural images with only the prompts adapted to the organ, so these values serve a relative comparison of models within one study on the same data and under the same normalization strategy, not as absolute quality figures ([Metric Catalog](Metric-Catalog#interpretation-notes)).

## Checking a Downstream Segmentation

A generated volume has been segmented, and the goal is to check whether the masks agree with the reference masks class by class. The predicted label map in `data/masks/predicted` and the reference in `data/masks/reference` hold the labels 1 (brain) and 2 (lesion), and the prediction is eroded by two voxels in the plane with the lesion shifted ([Segmentation Evaluation](Segmentation-Evaluation#loading-masks)). Masks are loaded with `Mask(label=k)`, one class per run ([Segmentation Evaluation](Segmentation-Evaluation#multi-class-label-maps)). The registry holds the Dice Similarity Coefficient (DSC), the Hausdorff Distance 95 (HD95), the Normalized Surface Dice (NSD) and the three voxel counts that `aggregate_volumes()` needs to condense the slice results into per-volume numbers ([Segmentation Evaluation](Segmentation-Evaluation#aggregating-slice-results)).

```python
from main import Mask, DICE, HAUSDORFF95, NSD, V_PRED, V_GT, TP

segmentation = MetricRegistry(DICE, HAUSDORFF95, NSD, V_PRED, V_GT, TP)
pair = (Path("data/masks/predicted/subject01_seg.nii.gz"), Path("data/masks/reference/subject01_seg.nii.gz"))
for label in (1, 2):
    per_slice = evaluate(*pair, registry=segmentation, normalization=Mask(label=label))
    print(per_slice.to_frame()[["image_id", "normalization", "is_empty", "dice", "hausdorff95", "nsd"]].iloc[[1, 5]].round(3).to_string())
    print(per_slice.aggregate_volumes().round(3).to_string())
```

```text
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
             image_id normalization  is_empty   dice  hausdorff95    nsd
1  subject01_seg_s001  mask_label_1     False  0.761        2.828  0.000
5  subject01_seg_s005  mask_label_1     False  0.920        4.415  0.031
                v_pred     v_gt       tp   dice     vs  vs_signed
image_id
subject01_seg  32276.0  37392.0  31852.0  0.914  0.927     -0.147
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
             image_id normalization  is_empty   dice  hausdorff95    nsd
1  subject01_seg_s001  mask_label_2      True    NaN          NaN    NaN
5  subject01_seg_s005  mask_label_2     False  0.652        5.0  0.178
               v_pred    v_gt     tp   dice     vs  vs_signed
image_id
subject01_seg  1044.0  1048.0  624.0  0.597  0.998     -0.004
```

The column `normalization` names the class of each run. For the brain the per-volume Dice value of 0.914 comes from the summed counts and not from a mean of per-slice values, and the negative `vs_signed` states that the eroded prediction is smaller than the reference. For the lesion the volumetric similarity of 0.998 shows that predicted and reference lesion have nearly the same size, while the Dice value of 0.597 shows that they overlap only partly, which is the signature of a shifted structure ([Metric Catalog](Metric-Catalog#segmentation-metrics)). Slice 1 holds no lesion on either side and is skipped under label 2. In slice mode `hausdorff95` and the tolerance of `nsd` are counted in voxels, and the aggregation leaves both metrics out because they cannot be rebuilt from per-slice values ([Scoring Modes](Scoring-Modes#comparability)). Per-volume distances in millimeters require a run in volume mode, which passes the voxel spacing of the file, (3.0, 0.9, 0.9) mm, to the metrics ([Segmentation Evaluation](Segmentation-Evaluation#distances-and-spacing)).

```python
distances = MetricRegistry(DICE, HAUSDORFF95, NSD)
for label in (1, 2):
    per_volume = evaluate(*pair, registry=distances, mode="volume", normalization=Mask(label=label))
    print(per_volume.to_frame()[["image_id", "normalization", "scoring", "dice", "hausdorff95", "nsd"]].round(3).to_string())
```

```text
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
        image_id normalization scoring   dice  hausdorff95    nsd
0  subject01_seg  mask_label_1  volume  0.914        2.546  0.735
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_seg.nii.gz] tensor size: (12, 1, 128, 128)
        image_id normalization scoring   dice  hausdorff95    nsd
0  subject01_seg  mask_label_2  volume  0.597        4.381  0.375
```

The Dice values of the volume runs agree with the aggregated values of the slice runs, because Dice is computed from the same counts in both modes. The distances are now in millimeters, and the tolerance of `nsd` is one millimeter. For the brain, 95 % of the boundary points lie within 2.546 mm of the reference boundary, and 73.5 % of the surface lies within the tolerance of one millimeter. The shifted lesion reaches an HD95 of 4.381 mm and only 37.5 % of its surface within the tolerance. Both numbers describe the whole three-dimensional surface and are not compared with the per-slice voxel distances above ([Scoring Modes](Scoring-Modes#comparability)).

## Evaluating Two-Dimensional Image Pairs

Generated slices are often stored as ordinary images. The directories `data/png/generated` and `data/png/reference` each hold two files in the Portable Network Graphics (PNG) format, which are paired by name like volumes. Every PNG image is loaded as a single slice without spacing ([Loading Images](Loading-Images#supported-formats)). The registry combines the FR metrics PSNR and SSIM, the NR metric BRISQUE and the single-backbone DreamSim variant `dino_vitb16`, whose weights are loaded from `models/dreamsim` on first use ([Selecting Metrics](Selecting-Metrics#dreamsim)).

```python
from main import dreamsim_spec

images = MetricRegistry(PSNR, SSIM, BRISQUE, dreamsim_spec(dreamsim_type="dino_vitb16"))
pairs = evaluate(Path("data/png/generated"), Path("data/png/reference"), registry=images)
print(pairs.to_frame()[["image_id", "mode", "scoring", "psnr", "ssim", "brisque", "dreamsim_dino_vitb16"]].round(3).to_string())
```

```text
[case01.png] tensor size: (1, 1, 128, 128)
[case01.png] tensor size: (1, 1, 128, 128)
...
[case02.png] tensor size: (1, 1, 128, 128)
[case02.png] tensor size: (1, 1, 128, 128)
      image_id            mode scoring    psnr   ssim  brisque  dreamsim_dino_vitb16
0  case01_s000  full_reference   slice  27.543  0.837   42.328                 0.158
1  case02_s000  full_reference   slice  27.810  0.846   48.804                 0.169
```

Each image yields exactly one row with the slice index 0 in its identifier. The output omits the message of the DreamSim backend about its cached weights, which appears when the metric is first built. The variant appears in its own column `dreamsim_dino_vitb16` after the fixed columns, because only the default configuration `dreamsim` has a fixed field in the record ([Results and Reports](Results-and-Reports#columns)). The DreamSim values of both pairs are close to 0, so the generated slices resemble their targets in layout and shape, while BRISQUE describes each generated image on its own without using the target. NIQE is not registered here, because the NIQE backend fails on a batch of exactly one slice and would leave the column empty for every two-dimensional image, as described in [Quick Start](Quick-Start#command-line) and [Troubleshooting](Troubleshooting). A PNG image cannot be scored in volume mode, because it has no spatial depth axis ([Scoring Modes](Scoring-Modes#volume-mode)).

## Sensitivity to the Normalization Strategy

The normalization strategy decides which raw interval is mapped onto [0, 1] and thereby influences every score ([Normalization](Normalization#why-the-loader-normalizes)). The goal is to see this influence directly, so the same pair of volumes is evaluated with PSNR under `MinMax()` and under `Percentile()`, and both PSNR columns are placed side by side by joining the two tables on `image_id`.

```python
from main import MinMax, Percentile

sensitivity = MetricRegistry(PSNR)
paths = (Path("data/generated/model_b/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"))
minmax = evaluate(*paths, registry=sensitivity, normalization=MinMax()).to_frame()
percentile = evaluate(*paths, registry=sensitivity, normalization=Percentile()).to_frame()
side_by_side = minmax[["image_id", "is_empty", "scale_hi", "psnr"]].merge(
    percentile[["image_id", "scale_hi", "psnr"]], on="image_id", suffixes=("_minmax", "_percentile"))
print(side_by_side.iloc[[1, 5, 10]].round(3).to_string())
scored_rows = side_by_side[~side_by_side.is_empty]
print(scored_rows[["psnr_minmax", "psnr_percentile"]].mean().round(3).to_string())
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
             image_id  is_empty  scale_hi_minmax  psnr_minmax  scale_hi_percentile  psnr_percentile
1   subject01_t1_s001     False           1254.0       30.100               1177.0           29.550
5   subject01_t1_s005     False           1254.0       25.241               1177.0           24.734
10  subject01_t1_s010     False           1254.0       30.130               1177.0           29.580
psnr_minmax        27.900
psnr_percentile    27.364
```

The same voxels yield a PSNR that is about 0.5 dB lower under `Percentile()`, because the 99.5th percentile of the target lies at 1177 instead of its maximum of 1254, so the mapping onto [0, 1] stretches the intensities and every difference between input and target grows ([Normalization](Normalization#logged-columns)). Neither number is more correct than the other. They belong to different scales, and a difference of this size between two models would be an artifact if one model were scored under `MinMax()` and the other under `Percentile()`. Runs are therefore comparable only under the same normalization strategy, and the column `normalization` of every row identifies the strategy so that tables from different runs are not mixed by accident.
