# Scoring Modes

This page describes the two scoring modes of the framework. It explains slice mode, which scores every two-dimensional slice separately, and volume mode, which scores a whole three-dimensional volume once, the metrics that serve each mode, the units and estimators that differ between the modes, and the aggregation of slice results per volume. The argument `mode` of `evaluate()` and the option `--mode` of the reference script select the mode, and [Core Concepts](Core-Concepts#data-flow) places the choice in the data flow of a run.

## Slice Mode

Slice mode is the default and the only mode for two-dimensional methods, which includes every image quality metric except Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM). The evaluator `IQAEvaluator` hands each metric a batch of slices with the shape `(N, C, H, W)` and produces one row per slice. The column `scoring` holds `slice`, the column `slice_index` holds the position of the slice in the volume, and the column `image_id` combines the file name without extensions with the suffix `_s<NNN>`, where `<NNN>` is the slice index with three digits, as in `subject01_t1_s005`. When an evaluator is built with a `source_model`, the identifier is prefixed with that name and a slash, as in `model_a/subject01_t1_s005` ([Core Concepts](Core-Concepts#data-flow)).

A slice is skipped only when there is nothing to measure on either side. In a Full-Reference (FR) evaluation, a slice is marked with `is_empty` and left without metric values only when it is empty in the input and in the target. In a No-Reference (NR) evaluation, the input alone decides. A slice that is empty on one side only, such as a blank prediction over an occupied reference, is a real failure of the input and is scored like any other slice. [Normalization](Normalization#empty-slices) describes how each normalization strategy decides which slices are empty.

The remaining slices are passed to each metric in batches of up to 32 slices. The batch size is the module constant `BATCH_SIZE` in `iqaevaluator.iqa_evaluator` and is read at the time of the run, so it can be lowered when a metric fails with an out-of-memory error on the Graphics Processing Unit (GPU). The following example evaluates one generated volume against its target with PSNR and SSIM in slice mode and prints the batch size.

```python
from pathlib import Path
from main import evaluate, MetricRegistry, PSNR, SSIM
import iqaevaluator.iqa_evaluator as iqa_evaluator

print(iqa_evaluator.BATCH_SIZE)
registry = MetricRegistry(PSNR, SSIM)
columns = ["image_id", "scoring", "slice_index", "is_empty", "psnr", "ssim"]
slices = evaluate(Path("data/generated/model_a/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"), registry=registry)
print(slices.to_frame()[columns].round(3).to_string())
```

```text
32
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
             image_id scoring  slice_index  is_empty    psnr   ssim
0   subject01_t1_s000   slice            0      True     NaN    NaN
1   subject01_t1_s001   slice            1     False  31.299  0.939
2   subject01_t1_s002   slice            2     False  29.280  0.891
3   subject01_t1_s003   slice            3     False  28.403  0.862
4   subject01_t1_s004   slice            4     False  27.934  0.841
5   subject01_t1_s005   slice            5     False  27.737  0.839
6   subject01_t1_s006   slice            6     False  27.697  0.838
7   subject01_t1_s007   slice            7     False  27.977  0.844
8   subject01_t1_s008   slice            8     False  28.327  0.860
9   subject01_t1_s009   slice            9     False  29.336  0.892
10  subject01_t1_s010   slice           10     False  31.302  0.938
11  subject01_t1_s011   slice           11      True     NaN    NaN
```

Slices 0 and 11 are empty in both files, so they are marked with `is_empty` and carry no scores. A lower batch size is set by assigning the module attribute before the run, as in `iqa_evaluator.BATCH_SIZE = 8`.

## Volume Mode

Volume mode treats a whole volume as one sample. The evaluator `VolumeEvaluator` hands each metric one tensor of the shape `(1, C, D, H, W)` and produces exactly one row per volume, in which `scoring` holds `volume`, `slice_index` is empty and `is_empty` is always `False`, because the flag describes a skipped slice and a volume row is never skipped. The identifier is the file name without extensions, again prefixed with the `source_model` when one is set. Empty slices are not filtered in this mode. Removing slices from a volume would change its geometry, the body would gain holes, and surface distances would measure edges that do not exist. Metrics that need the voxel size, such as the distance metrics, are built per image geometry with the spacing of the file.

Volume mode requires a real spatial depth axis, which the loader reports as `is_volumetric` ([Loading Images](Loading-Images#the-image-loader)). A file that fails this requirement is skipped with a message and counted at the end of the run. This applies to Portable Network Graphics (PNG) and Joint Photographic Experts Group (JPEG) images, to a single slice in any format and to four-dimensional scans whose frames are time steps. Input and target must further have identical voxel spacing. Otherwise the evaluator raises a `ValueError`, which `evaluate()` prints as `evaluation failed` for that file, because comparing volumes on different grids would measure the difference in resolution instead of image quality. Resampling lies outside the scope of the framework. The spacing is compared for exact equality. Neuroimaging Informatics Technology Initiative (NIfTI) headers store voxel sizes in single precision, so a NIfTI input and a target in a SimpleITK format on the same grid are rejected, as described in [Loading Images](Loading-Images#the-image-loader). Input and target of one evaluation are therefore best stored in the same format. The following example evaluates the pair from the previous section in volume mode.

```python
volume = evaluate(Path("data/generated/model_a/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"), registry=registry, mode="volume")
print(volume.to_frame()[columns].round(3).to_string())
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
       image_id scoring slice_index  is_empty    psnr   ssim
0  subject01_t1  volume        None     False  29.544  0.927
```

The single row holds one PSNR and one SSIM value for the whole volume, including the two empty slices. The following example requests volume mode for a PNG pair and for a four-dimensional NIfTI file. Both files are skipped, and the result table stays empty.

```python
png = evaluate(Path("data/png/generated/case01.png"), Path("data/png/reference/case01.png"), registry=registry, mode="volume")
print(len(png.to_frame()))
series = evaluate(Path("data/other/timeseries_4d.nii.gz"), registry=registry, mode="volume")
print(len(series.to_frame()))
```

```text
[case01.png] tensor size: (1, 1, 128, 128)
[case01.png] tensor size: (1, 1, 128, 128)
[case01.png] skipped: this is not a 3D volume. Its slices are not stacked along a spatial axis, which is the case for PNG and JPEG images, for a single slice, and for 4D scans whose frames are time steps.

1 file(s) were skipped: their slices are not stacked along a spatial axis, so there is no 3D body to score. Run again with mode="slice" to score them one slice at a time.
0
[timeseries_4d.nii.gz] tensor size: (18, 1, 64, 64)
[timeseries_4d.nii.gz] skipped: this is not a 3D volume. Its slices are not stacked along a spatial axis, which is the case for PNG and JPEG images, for a single slice, and for 4D scans whose frames are time steps.

1 file(s) were skipped: their slices are not stacked along a spatial axis, so there is no 3D body to score. Run again with mode="slice" to score them one slice at a time.
0
```

The following example pairs an input with a slice thickness of 2.5 mm with a target of 3.0 mm. The evaluator rejects the pair, `evaluate()` reports the failure for the file and continues with the next one.

```python
mismatch = evaluate(Path("data/broken/spacing/generated"), Path("data/broken/spacing/reference"), registry=registry, mode="volume")
print(len(mismatch.to_frame()))
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[data/broken/spacing/generated/subject01_t1.nii.gz] evaluation failed: 'subject01_t1.nii.gz' and 'subject01_t1.nii.gz' are recorded at different voxel sizes ((2.5, 0.8999999761581421, 0.8999999761581421) vs (3.0, 0.8999999761581421, 0.8999999761581421), in millimetres as depth/height/width). Comparing them directly would measure that size difference rather than image quality. Resample one onto the other's grid first — and note that which one you resample changes the scores.
0
```

On the command line, the option `--mode volume` selects volume mode. The reference script registers all 18 metrics of `BUILTIN_METRICS`, of which only PSNR and SSIM serve volume mode, so the run reports the 16 skipped metrics once and then scores each volume with the remaining two. The following call evaluates the two volumes of `model_a` against their targets.

```bash
python src/main.py data/generated/model_a data/reference --mode volume
```

```text
Some metrics cannot be scored in volume mode and will be skipped.

  brisque, clip_iqa_brain, clip_iqa_lung, clipiqa, dists, fsim, gmsd, ilniqe, lpips, maniqa, musiq, niqe, paq2piq, piqe, radimagenet_lpips, vsi
  This metric compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body.

To score them, run again with mode="slice".

[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)
CSV written: report/IXI661_report.csv
...
Report written: report/IXI661_report.csv
```

The written report of comma-separated values (CSV) holds two rows, one per volume. The summary statistics that the script prints after the CSV line are omitted above.

## Metric Support

Only `psnr`, `ssim` and the 11 segmentation metrics of `SEGMENTATION_METRICS` serve volume mode. Every other metric declares in its specification why it cannot, and `evaluate()` skips it with the message shown above, as described in [Selecting Metrics](Selecting-Metrics#filtering-by-scoring-mode). In volume mode, PSNR and SSIM come from MONAI instead of pyiqa. The class `MonaiPSNRMetric` in `iqaevaluator.volumetric_iqa` wraps `PSNRMetric` with `max_val=1.0`, which matches the normalized value range of the loader. The class `MonaiSSIMMetric` wraps `SSIMMetric` with `spatial_dims=3` and `data_range=1.0`, so the structural comparison uses a three-dimensional Gaussian window that sees structure across slices. The preferred window size of 11 voxels is shrunk at call time to the largest odd size that fits every spatial axis of the volume, but never below 3, because a smaller window measures no structure at all. A volume with fewer than three slices therefore keeps a window that does not fit, MONAI rejects the call, and the evaluator prints `metric 'ssim' failed` and leaves the value empty. Such a stack is scored in slice mode instead.

## Comparability

The same metric name does not denote the same estimator in both modes. The following table lists the metrics whose unit or estimator changes with the mode.

| Metric | Slice mode | Volume mode |
|---|---|---|
| `hausdorff95`, `assd` | Distance in voxels, because no spacing is passed | Distance in millimeters, because the voxel spacing of the file is passed |
| `nsd` | Default tolerance `class_thresholds=[1.0]` means one voxel | The same default means one millimeter |
| `boundary_iou` | Band measured in voxels with a chessboard distance, the definition of the original publication | Band measured in physical units with a Euclidean distance, equally thick along every axis of anisotropic data |
| `psnr`, `ssim` | Estimator of pyiqa on each slice | Estimator of MONAI over the whole volume, SSIM with a three-dimensional window |

For `nsd` the mode changes what the metric measures and not only its scale. On data with 0.5 mm voxels, volume mode is twice as forgiving as slice mode, and on data with 2 mm voxels half as forgiving. An explicit `class_thresholds` argument to the builder puts both modes on one scale, as shown in [Selecting Metrics](Selecting-Metrics#configurable-segmentation-metrics). The remaining segmentation metrics `dice`, `panoptic_quality`, `vs`, `vs_signed`, `v_pred`, `v_gt` and `tp` are computed by the same function in both modes, but a per-slice value and a per-volume value still describe different samples. A column is therefore compared only against other runs in the same mode.

## Aggregation

A per-slice run of the segmentation metrics can be condensed into correct per-volume numbers with `aggregate_volumes()`, which sums the voxel counts `v_pred`, `v_gt` and `tp` of every volume before it forms the ratios `dice`, `vs` and `vs_signed`, instead of averaging per-slice ratios. Distance and perceptual metrics cannot be rebuilt from per-slice values and require a run in volume mode. [Segmentation Evaluation](Segmentation-Evaluation#aggregating-slice-results) describes the method and shows that its Dice value agrees with the value of a run in volume mode.
