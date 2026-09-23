# Segmentation Evaluation

This page describes how segmentation masks are evaluated. It explains the loading of masks with the normalization strategy `Mask()`, the evaluation of multi-class label maps one class at a time, masks stored as color images, the loading of probability maps and of instance maps, the policy for empty masks, the units of the distance metrics, the aggregation of per-slice results into per-volume numbers and the error that an unsuitable strategy produces. The [Metric Catalog](Metric-Catalog#segmentation-metrics) describes the 11 segmentation metrics themselves, and [Scoring Modes](Scoring-Modes) explains how their units change between slice mode and volume mode. The examples use the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory), which this page defines in its first example, and each directory holds one mask.

## Loading Masks

Segmentation masks pass through the same loader, registry, evaluator and result infrastructure as intensity images, with the predicted mask as input and the reference mask as target. The binary segmentation metrics require tensors that hold exactly the values 0 and 1 and reject any other tensor, so masks are loaded with `Mask()`, the one normalization strategy for segmentation masks. `MinMax()` and `Percentile()` treat a mask like a graded image, and `Raw()` keeps the stored values, which fails the check for a label map with several classes or for a 0/255 image. `Mask()` binarizes at load time with the function `as_mask()` of `iqaevaluator.segmentation_metrics.volume`, so the loader and the metric functions apply one rule. The following table lists how `as_mask()` treats each kind of array.

| Array | Rule |
|---|---|
| Boolean array | Taken as it is |
| Integer array | Label map, every non-zero value is foreground, `Mask(label=k)` keeps only the value `k` |
| Float array holding only finite, whole, non-negative values | Label map, treated like an integer array, which covers Digital Imaging and Communications in Medicine (DICOM) masks that always decode to `float32` |
| Any other float array | Probability map, cut at `threshold` (default 0.5) with `value >= threshold`, values outside [0, 1] raise a `ValueError`, and `label` raises a `ValueError` because a probability map has no classes |

A 0/255 mask in the Portable Network Graphics (PNG) format and a 0/1 mask in the Neuroimaging Informatics Technology Initiative (NIfTI) format therefore binarize identically. The tensor is `float32` with exactly the values 0 and 1, a slice counts as empty exactly when it holds no foreground voxel, and the columns `scale_lo` and `scale_hi` stay empty because nothing is scaled ([Normalization](Normalization#strategies)). The following example evaluates a predicted label map against its reference with all 11 segmentation metrics in slice mode. The reference holds the labels 1 (brain) and 2 (lesion) on 12 slices of 128 by 128 voxels, and the prediction is eroded by two voxels in the plane.

```python
from pathlib import Path

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import ImageLoader, find_matching_target, list_images, load_pair
from iqaevaluator.metrics import SEGMENTATION_METRICS, MetricRegistry
from iqaevaluator.normalization import Mask, MinMax


def run(inputs, targets=None, *, registry, mode="slice", normalization=MinMax(), source_model=None):
    """Evaluate every image under the directory `inputs` against its match under `targets`."""
    applicable, skipped = registry.select(mode)
    for item in skipped:
        print(f"skipped {item.name}: this metric {item.reason}")
    run_registry = MetricRegistry(*applicable)
    available = list_images(targets) if targets is not None else []
    records = []
    for path in list_images(inputs):
        match = find_matching_target(path, available)
        try:
            if match is not None:
                image, target = load_pair(path, match, normalization)
            else:
                image, target = ImageLoader(path, normalization), None
            evaluator = build_evaluator(image, target, run_registry, mode, source_model)
            records += evaluator.run_evaluation()
        except ValueError as exc:
            print(f"[{path.name}] not evaluated: {exc}")
    return EvaluationResult.from_records(records, run_registry)


registry = MetricRegistry(*SEGMENTATION_METRICS)
names = [spec.name for spec in SEGMENTATION_METRICS]
masks = run(Path("data/masks/predicted"), Path("data/masks/reference"), registry=registry, normalization=Mask())
frame = masks.to_frame()
print(frame[["image_id", "normalization", "is_empty"] + names].iloc[[0, 1, 5, 6, 11]].round(3).to_string())
```

```text
              image_id normalization  is_empty   dice  hausdorff95  nsd   assd  panoptic_quality  boundary_iou     vs  vs_signed  v_pred    v_gt      tp
0   subject01_seg_s000          mask      True    NaN          NaN  NaN    NaN               NaN           NaN    NaN        NaN     NaN     NaN     NaN
1   subject01_seg_s001          mask     False  0.761        2.828  0.0  2.410             0.614         0.343  0.761     -0.478   280.0   456.0   280.0
5   subject01_seg_s005          mask     False  0.940        2.828  0.0  2.404             0.887         0.333  0.940     -0.119  5416.0  6104.0  5416.0
6   subject01_seg_s006          mask     False  0.940        2.828  0.0  2.404             0.887         0.333  0.940     -0.119  5416.0  6104.0  5416.0
11  subject01_seg_s011          mask      True    NaN          NaN  NaN    NaN               NaN           NaN    NaN        NaN     NaN     NaN     NaN
```

Under `Mask()` every non-zero label is foreground, so this run scores brain and lesion together. Slices 0 and 11 hold no foreground on either side and are skipped. The predicted boundary lies two voxels inside the reference boundary everywhere, so `hausdorff95` reports 2.828 voxels, the diagonal of two voxels, and `nsd` reports 0 because no boundary point lies within the default tolerance of one voxel. The negative `vs_signed` states that the prediction is smaller than the reference, and `tp` equals `v_pred` because the eroded prediction lies entirely inside the reference. The segmentation metrics appear after the fixed columns of the result table, because they are not built in ([Core Concepts](Core-Concepts#components)).

## Multi-Class Label Maps

A multi-class label map is evaluated one class per run. `Mask(label=k)` keeps only the voxels with the value `k`, writes `mask_label_<k>` into the column `normalization`, and a slice without that class on either side counts as empty. There is no one-hot path. Every adapter requires a single channel and rejects a batch with more than one channel with a `ValueError` whose message points to `Mask(label=k)`. The following example scores the lesion, label 2, with the Dice Similarity Coefficient (DSC), the Hausdorff Distance 95 (HD95) and the three voxel counts.

```python
from iqaevaluator.metrics import DICE, HAUSDORFF95, TP, V_GT, V_PRED

counts = MetricRegistry(DICE, HAUSDORFF95, V_PRED, V_GT, TP)
lesion = run(Path("data/masks/predicted"), Path("data/masks/reference"), registry=counts, normalization=Mask(label=2))
print(lesion.to_frame()[["image_id", "normalization", "is_empty", "dice", "hausdorff95", "v_pred", "v_gt", "tp"]].iloc[[2, 3, 5, 8, 9]].round(3).to_string())
```

```text
             image_id normalization  is_empty   dice  hausdorff95  v_pred   v_gt     tp
2  subject01_seg_s002  mask_label_2      True    NaN          NaN     NaN    NaN    NaN
3  subject01_seg_s003  mask_label_2     False  0.265          5.0    49.0   49.0   13.0
5  subject01_seg_s005  mask_label_2     False  0.652          5.0   273.0  273.0  178.0
8  subject01_seg_s008  mask_label_2     False  0.265          5.0   49.0   49.0   13.0
9  subject01_seg_s009  mask_label_2      True    NaN          NaN     NaN    NaN    NaN
```

The lesion occupies slices 3 to 8 only, so the other slices are empty in both masks under this label. The predicted lesion has the size of the reference lesion but is shifted, which the low Dice values at equal counts show. A second run with `Mask(label=1)` scores the brain.

## PNG Masks

A two-dimensional mask stored as PNG with the values 0 and 255 is loaded with the same strategy. The following example scores a PNG pair that was cut from slice 6 of the NIfTI masks above.

```python
png = run(Path("data/masks/png/predicted"), Path("data/masks/png/reference"), registry=counts, normalization=Mask())
print(png.to_frame()[["image_id", "dice", "hausdorff95", "v_pred", "v_gt", "tp"]].round(3).to_string())
```

```text
           image_id  dice  hausdorff95  v_pred    v_gt      tp
0  case01_mask_s000  0.94        2.828  5416.0  6104.0  5416.0
```

The counts and scores equal those of slice 6 in the NIfTI run, because both files binarize to the same mask. The PNG file has no spacing, so `hausdorff95` is in voxels, as in every run in slice mode.

## Color Masks

A mask is sometimes stored as a color image, for example after an export from a viewer. Under `Mask()` and `Raw()` the loader accepts such a file only when its three channels are identical, and it then keeps one channel without a message. A file whose channels differ is refused, because mixing the channels of a colored rendering would invent labels that were never there, and the segmentation metrics would return plausible but wrong values. The directory `data/masks/png_rgb/reference` holds the reference mask of the previous section stored as red-green-blue (RGB) image with three equal channels, and `data/masks/png_rgb/predicted` holds a rendering in which the brain is red and the lesion is yellow.

```python
reference_rgb = ImageLoader(Path("data/masks/png_rgb/reference/case01_mask.png"), Mask())
print(reference_rgb.channels, tuple(reference_rgb.tensor.shape))
colored = run(Path("data/masks/png_rgb/predicted"), Path("data/masks/png_rgb/reference"), registry=counts, normalization=Mask())
print(len(colored.to_frame()))
```

```text
1 (1, 1, 128, 128)
[case01_mask.png] not evaluated: [case01_mask.png] this is a colour image, and a mask or instance map must be unambiguous. Supply it as a single-channel file (a 0/1 or 0/255 mask, or an integer label map) instead of a coloured rendering.
0
```

The remedy is a single-channel file, either a 0/1 or 0/255 mask or an integer label map, which `Mask(label=k)` then splits into classes ([Multi-Class Label Maps](#multi-class-label-maps)).

## Probability Maps

A float array with fractional values is a probability map and is cut at `threshold`. The following example loads a probability map of the brain against the reference label map with two thresholds and condenses the per-slice counts per volume with `aggregate_volumes()`, which the section [Aggregating Slice Results](#aggregating-slice-results) describes.

```python
for threshold in (0.5, 0.8):
    probability = run(Path("data/masks/probability"), Path("data/masks/reference"), registry=counts, normalization=Mask(threshold=threshold))
    print(threshold)
    print(probability.aggregate_volumes()[["v_pred", "v_gt", "tp", "dice"]].round(3).to_string())
```

```text
0.5
                v_pred     v_gt       tp  dice
image_id                                      
subject01_seg  38440.0  38440.0  38440.0   1.0
0.8
                v_pred     v_gt       tp   dice
image_id                                       
subject01_seg  35840.0  38440.0  35840.0  0.965
```

At the threshold 0.5 the probability map reproduces the reference exactly, and at 0.8 the mask shrinks and the Dice value drops to 0.965. Values outside [0, 1] are rejected, because they usually mean raw logits without a sigmoid activation, and `label` combined with a probability map is rejected as well. In both cases `Mask()` raises a `ValueError` during loading, and `run()` reports the file as not evaluated.

```python
failed = run(Path("data/masks/probability"), Path("data/masks/reference"), registry=counts, normalization=Mask(label=1))
print(len(failed.to_frame()))
```

```text
[subject01_seg.nii.gz] not evaluated: [subject01_seg.nii.gz] as_mask got label=1, which selects one class of an integer-valued label map, but this float array holds fractional, negative or non-finite values (a probability map?). Drop label to threshold it, or pass a label map.
0
```

## Instance Maps

The Panoptic Quality (PQ) evaluates instances, so it needs a map in which every object carries its own integer identifier. Such a map is loaded with `Raw()`, which keeps the stored values and data type. Among the segmentation metrics, only `panoptic_quality` accepts a `Raw()` tensor, and every other metric rejects it unless it happens to be binary, so `Raw()` is intended for instance maps and not for segmentation masks. The adapter requires finite, integer-valued, single-channel tensors and applies the same empty-mask policy as `dice`. The following example loads two instance maps of six and five cells with `Raw()` in volume mode. The prediction drops one cell, shifts every cell by two voxels and shrinks one of them.

```python
from iqaevaluator.metrics import PANOPTIC_QUALITY
from iqaevaluator.normalization import Raw
from iqaevaluator.segmentation_metrics.monai_metrics import panoptic_quality_metric

instances = run(Path("data/instances/predicted"), Path("data/instances/reference"), registry=MetricRegistry(PANOPTIC_QUALITY), mode="volume", normalization=Raw())
print(instances.to_frame()[["image_id", "normalization", "panoptic_quality"]].round(3).to_string())
```

```text
  image_id normalization  panoptic_quality
0  cells01           raw             0.524
```

The score is the product of the segmentation quality, the mean intersection over union (IoU) of the matched instances, and the recognition quality, the detection score over matched and unmatched instances. The builder `panoptic_quality_metric()` returns either factor alone through the argument `metric_name` with the values `sq` and `rq`, under the same column name `panoptic_quality`. The following example computes both factors in two runs.

```python
for factor in ("sq", "rq"):
    part = run(Path("data/instances/predicted"), Path("data/instances/reference"), registry=MetricRegistry(panoptic_quality_metric(metric_name=factor)), mode="volume", normalization=Raw())
    print(factor, round(part.to_frame()["panoptic_quality"].iloc[0], 3))
```

```text
sq 0.721
rq 0.727
```

The product of 0.721 and 0.727 gives the PQ of 0.524 above. A binary mask loaded with `Mask()` is accepted by the adapter as well and is scored as a single instance, so its PQ reduces to an IoU-based score of the whole foreground. The following example loads the same instance maps with `Mask()`, which merges all cells into one instance.

```python
merged = run(Path("data/instances/predicted"), Path("data/instances/reference"), registry=MetricRegistry(PANOPTIC_QUALITY), mode="volume", normalization=Mask())
print(merged.to_frame()[["image_id", "normalization", "panoptic_quality"]].round(3).to_string())
```

```text
  image_id normalization  panoptic_quality
0  cells01          mask             0.566
```

## Empty Masks

The adapters apply one policy for empty masks before the backend sees the data, so the answers of MONAI for these cases, such as infinity, `NaN` or a Dice value of 1 for two empty masks, never reach a record. The MONAI-backed metrics and `panoptic_quality` decide with the function `empty_policy` of `iqaevaluator.segmentation_metrics.volume`, and `vs`, `vs_signed`, `boundary_iou` and the counts reach the corresponding values through their own arithmetic. The following table lists the value of each metric when exactly one mask is empty and when both masks are empty. The run shown below produces every value of the table.

| Metric | One mask empty | Both masks empty |
|---|---|---|
| `dice`, `nsd`, `panoptic_quality`, `boundary_iou`, `vs` | 0.0 | Empty |
| `hausdorff95`, `assd` | Empty, no finite distance exists | Empty |
| `vs_signed` | −2.0 for an empty prediction and 2.0 for an empty reference, by its arithmetic | Empty |
| `v_pred`, `v_gt`, `tp` | The counts, with 0 on the empty side | 0 |

No value is ever infinite. In slice mode, a slice that is empty on both sides is skipped before any metric runs, so its row carries `is_empty` and no values at all, and `aggregate_volumes()` fills its counts with zeros. In volume mode, an empty volume is scored, and the policy produces the row for both empty masks. The following example writes three synthetic pairs of masks into `report/emptymasks/`, one with an empty prediction, one with an empty reference and one with both masks empty, and evaluates them in volume mode with all 11 segmentation metrics.

```python
import numpy as np
import nibabel as nib

root = Path("report/emptymasks")

def write_mask(name, side, filled):
    mask = np.zeros((16, 16, 4), dtype=np.uint8)
    if filled:
        mask[4:12, 4:12, :] = 1
    path = root / side / f"{name}.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask, np.eye(4)), str(path))

write_mask("pred_empty", "predicted", False)
write_mask("pred_empty", "reference", True)
write_mask("ref_empty", "predicted", True)
write_mask("ref_empty", "reference", False)
write_mask("both_empty", "predicted", False)
write_mask("both_empty", "reference", False)

policy = run(root / "predicted", root / "reference", registry=registry, mode="volume", normalization=Mask())
print(policy.to_frame()[["image_id"] + names].to_string())
```

```text
     image_id  dice hausdorff95  nsd  assd  panoptic_quality  boundary_iou   vs  vs_signed  v_pred   v_gt   tp
0  both_empty   NaN        None  NaN  None               NaN           NaN  NaN        NaN     0.0    0.0  0.0
1  pred_empty   0.0        None  0.0  None               0.0           0.0  0.0       -2.0     0.0  256.0  0.0
2   ref_empty   0.0        None  0.0  None               0.0           0.0  0.0        2.0  256.0    0.0  0.0
```

`NaN` and `None` both denote an empty value. pandas shows `None` for the columns `hausdorff95` and `assd` because no row of this run holds a number in them. The following example evaluates the same pairs in slice mode and condenses them per volume. The slices of the pair with both masks empty are skipped, and their counts are filled with zeros in the aggregation, so the Dice value of that volume stays empty because its denominator is zero.

```python
policy_slices = run(root / "predicted", root / "reference", registry=registry, normalization=Mask())
print(policy_slices.to_frame()[["image_id", "is_empty", "dice", "hausdorff95", "vs_signed", "v_pred", "v_gt", "tp"]].iloc[[0, 4, 8]].to_string())
print(policy_slices.aggregate_volumes().to_string())
```

```text
          image_id  is_empty  dice  hausdorff95  vs_signed  v_pred  v_gt   tp
0  both_empty_s000      True   NaN          NaN        NaN     NaN   NaN  NaN
4  pred_empty_s000     False   0.0          NaN       -2.0     0.0  64.0  0.0
8   ref_empty_s000     False   0.0          NaN        2.0    64.0   0.0  0.0
            v_pred   v_gt   tp  dice   vs  vs_signed
image_id                                            
both_empty     0.0    0.0  0.0   NaN  NaN        NaN
pred_empty     0.0  256.0  0.0   0.0  0.0       -2.0
ref_empty    256.0    0.0  0.0   0.0  0.0        2.0
```

## Distances and Spacing

The distance metrics `hausdorff95`, `assd` and `nsd` convert voxel counts into physical units only when a spacing is available. Slice mode passes no spacing, so their values are in voxels. Volume mode passes the spacing of the file, so their values are in millimeters, and `boundary_iou` measures its band in physical units as well. When a metric is built for volume mode without a spacing, the builder prints a warning and counts in voxels. This happens only when a metric is requested from the registry directly, because `VolumeEvaluator` accepts only volumetric files, and a file counts as volumetric only when it carries a spacing. The following example requests both instances without a spacing.

```python
from iqaevaluator.metrics import BOUNDARY_IOU

direct = MetricRegistry(HAUSDORFF95, BOUNDARY_IOU)
hausdorff = direct.get_metric("hausdorff95", "volume", None)
band = direct.get_metric("boundary_iou", "volume", None)
print(type(hausdorff).__name__, type(band).__name__)
```

```text
[WARNING] no voxel size available, so this distance is counted in voxels rather than millimetres. Values are comparable between images on the same grid, but not between images recorded at different resolutions.
[WARNING] no voxel size available, so the boundary band is measured in voxels rather than physical units. A band of the same voxel width is physically thicker along a coarse axis, so through-plane boundary errors are judged more leniently than in-plane ones. Scores stay comparable between images on the same grid. To get an evenly thick band, use a format that records the voxel size (NIfTI, NRRD, MHA or DICOM).
MonaiSegmentationMetric BoundaryIoUMetric
```

An explicit `spacing` passed to a MONAI builder always wins over the spacing of the file, because a value pinned deliberately must not be replaced by whatever the current file says. The following example scores the label maps in volume mode once with the spacing of the file, (3.0, 0.9, 0.9) mm, and once with a spacing of one unit per voxel, which yields voxel distances.

```python
from iqaevaluator.segmentation_metrics.monai_metrics import hausdorff95_metric, average_surface_distance_metric, normalized_surface_dice_metric
from iqaevaluator.metrics import ASSD, NSD

distance_columns = ["image_id", "hausdorff95", "assd", "nsd"]
pair = (Path("data/masks/predicted"), Path("data/masks/reference"))
millimeters = run(*pair, registry=MetricRegistry(HAUSDORFF95, ASSD, NSD), mode="volume", normalization=Mask())
print(millimeters.to_frame()[distance_columns].round(3).to_string())
unit = [1.0, 1.0, 1.0]
voxels = run(*pair, registry=MetricRegistry(hausdorff95_metric(spacing=unit), average_surface_distance_metric(spacing=unit), normalized_surface_dice_metric(spacing=unit)), mode="volume", normalization=Mask())
print(voxels.to_frame()[distance_columns].round(3).to_string())
```

```text
        image_id  hausdorff95   assd   nsd
0  subject01_seg        2.546  0.578  0.75
        image_id  hausdorff95   assd   nsd
0  subject01_seg          2.0  0.412  0.95
```

With the spacing of the file, the distances are in millimeters and the tolerance of `nsd` is one millimeter. With the unit spacing, the same masks yield voxel distances, and the tolerance is one voxel. The per-volume values differ from the per-slice values of the first example, because the three-dimensional surface also includes the faces of the body perpendicular to the depth axis, which lie in the same slices in both masks and largely overlap.

## Aggregating Slice Results

Averaging per-slice scores is wrong for every ratio metric. The mean of per-slice ratios is not the ratio of the summed volume, and a slice holding three voxels would count as much as one holding three thousand. The method `aggregate_volumes()` of `EvaluationResult` therefore sums the counts `v_pred`, `v_gt` and `tp` of every volume first and divides once. The volume identifier is the slice identifier without its suffix `_sNNN`. The result is a DataFrame indexed by volume with the columns `v_pred`, `v_gt`, `tp`, `dice`, `vs` and `vs_signed`, in which the ratios are empty where the denominator is zero. The following example condenses the run with all 11 segmentation metrics from the first section.

```python
print(masks.aggregate_volumes().round(3).to_string())
```

```text
                v_pred     v_gt       tp   dice     vs  vs_signed
image_id                                                         
subject01_seg  33320.0  38440.0  33320.0  0.929  0.929     -0.143
```

Only metrics that can be rebuilt from per-slice counts appear. Distance and perceptual metrics such as `hausdorff95`, `assd`, `nsd`, `panoptic_quality`, `boundary_iou` or `lpips` cannot be reconstructed from per-slice values and are left out rather than averaged. Per-volume values of these metrics require a run in volume mode. The following example scores the same pair in volume mode and shows that the Dice value of the aggregation agrees with the Dice value of the whole volume, while `nsd` and `hausdorff95` differ from every per-slice value.

```python
whole = run(*pair, registry=registry, mode="volume", normalization=Mask())
print(whole.to_frame()[["image_id", "scoring", "dice", "hausdorff95", "nsd", "vs", "vs_signed", "v_pred", "v_gt", "tp"]].round(3).to_string())
```

```text
        image_id scoring   dice  hausdorff95   nsd     vs  vs_signed   v_pred     v_gt       tp
0  subject01_seg  volume  0.929        2.546  0.75  0.929     -0.143  33320.0  38440.0  33320.0
```

The method requires the three count metrics in the registry and raises a `ValueError` otherwise. It also refuses a result that was scored in volume mode, because there is nothing left to aggregate.

```python
try:
    whole.aggregate_volumes()
except ValueError as error:
    print(error)
try:
    run(*pair, registry=MetricRegistry(DICE), normalization=Mask()).aggregate_volumes()
except ValueError as error:
    print(error)
```

```text
This report was already scored one row per volume, so there is nothing left to aggregate. Use to_frame() to read it.
Volume-level numbers are built from the voxel counts v_pred, v_gt and tp, and this report has no v_pred, v_gt, tp column. Add the counting metrics to the registry and run again: MetricRegistry(..., V_PRED, V_GT, TP).
```

A count is missing only when the metric failed on that slice. Nothing about the slice is known then, so the totals of its volume stay empty, and a message starting with `Volume-level numbers are incomplete for` names the affected volumes. One incomplete volume does not invalidate the rest of the table.

## Unsuitable Strategies

Every binary segmentation metric checks its input with `require_binary` and `require_single_channel`. A probability map loaded with `MinMax()` or a label map loaded with `Raw()` is not binary, so the metric raises, the evaluator reports the batch as failed and leaves the values empty ([Core Concepts](Core-Concepts#fault-tolerance)). The following example loads the probability map with the default strategy.

```python
unsuitable = run(Path("data/masks/probability"), Path("data/masks/reference"), registry=MetricRegistry(DICE), normalization=MinMax())
print(unsuitable.to_frame()[["image_id", "dice"]].head(2).to_string())
```

```text
[data/masks/probability/subject01_seg.nii.gz] metric 'dice' batch failed: dice expects a binary mask with values in {0, 1}; load masks with normalization.Mask()
             image_id  dice
0  subject01_seg_s000   NaN
1  subject01_seg_s001   NaN
```

[Troubleshooting](Troubleshooting) lists this message among the other messages of the framework. The segmentation metrics are calibrated against independent reference implementations where the same quantity is available under the same convention, as described in [Testing and Calibration](Testing-and-Calibration).
