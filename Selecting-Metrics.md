# Selecting Metrics

This page shows how a registry is filled for a specific evaluation. It covers the import locations of the metric specifications, the construction of a registry from constants and bundles, the selection of subsets by property, the opt-in metric DreamSim, the configurable builders of the segmentation metrics and the filter that removes metrics unsuitable for the chosen scoring mode. [Core Concepts](Core-Concepts#registry) introduces the registry itself, and the [Metric Catalog](Metric-Catalog) describes every metric.

## Import Locations

Every metric is available as a metric specification (`MetricSpec`) constant whose name is the upper-case form of the metric name, such as `PSNR` for `psnr` or `RADIMAGENET_LPIPS` for `radimagenet_lpips`. The module `iqaevaluator.metrics` defines or re-exports all constants together with the bundles `BUILTIN_METRICS` and `SEGMENTATION_METRICS`, the DreamSim specification `DREAMSIM` and its builder `dreamsim_spec`, as well as the types `MetricRegistry`, `MetricSpec`, `ModeSupport` and `ModeUnsupported`. The builders of the configurable segmentation metrics are not re-exported. They reside in `iqaevaluator.segmentation_metrics.monai_metrics` (`dice_metric`, `hausdorff95_metric`, `normalized_surface_dice_metric`, `average_surface_distance_metric`, `panoptic_quality_metric`) and in `iqaevaluator.segmentation_metrics.boundary_iou` (`boundary_iou_metric`).

## Building a Registry

A registry contains exactly the specifications passed to it. The bundle `BUILTIN_METRICS` holds the 18 image quality metrics that are backed by the library pyiqa or by its plugins, and it is unpacked with `*` like any other sequence. DreamSim is not part of the bundle and is added explicitly. The method `register()` adds further specifications to an existing registry.

```python
from pathlib import Path
from iqaevaluator.metrics import BUILTIN_METRICS, DREAMSIM, LPIPS, NIQE, PSNR, SSIM, MetricRegistry

small = MetricRegistry(PSNR, SSIM)
full = MetricRegistry(*BUILTIN_METRICS)
with_dreamsim = MetricRegistry(*BUILTIN_METRICS, DREAMSIM)
print(len(small.specs), len(full.specs), len(with_dreamsim.specs))

small.register(LPIPS)
print([spec.name for spec in small.specs])
```

```text
2 18 19
['psnr', 'ssim', 'lpips']
```

Metric names are unique within a registry. Registering a specification whose name is already present replaces the previous specification and discards its cached metric instances, so the next use builds a new instance from the new specification. Constructing a registry is cheap, because no metric instance is built and no weights are loaded before a metric is first computed.

## Selecting by Property

Because the bundles are ordinary tuples of specifications, a subset is selected with a comprehension over the attributes of `MetricSpec`. The attribute `reference` is `False` for every No-Reference (NR) metric, and the attribute `direction` holds `higher_is_better`, `lower_is_better` or `not_ranked`. The following example builds a registry of all NR metrics and lists the image quality metrics for which a lower value means better quality.

```python
nr_only = MetricRegistry(*[spec for spec in BUILTIN_METRICS if spec.reference is False])
print([spec.name for spec in nr_only.specs])
print([spec.name for spec in BUILTIN_METRICS if spec.direction == "lower_is_better"])
```

```text
['clipiqa', 'clip_iqa_lung', 'clip_iqa_brain', 'brisque', 'niqe', 'musiq', 'maniqa', 'paq2piq', 'piqe', 'ilniqe']
['lpips', 'dists', 'radimagenet_lpips', 'gmsd', 'brisque', 'niqe', 'piqe', 'ilniqe']
```

An NR registry evaluates inputs without any target. The attribute `channels` (`gray` or `rgb`) and the scoring-mode attributes `slice_mode` and `volume_mode` allow further selections in the same way, as the table generator in the [Metric Catalog](Metric-Catalog#properties-of-all-metrics) shows.

## DreamSim

DreamSim is a learning-based Full-Reference (FR) metric that measures the cosine distance between image embeddings of Vision Transformers (ViT). The backbones stem from DINO, from Contrastive Language-Image Pre-training (CLIP) and from its open reimplementation OpenCLIP, among others. It is kept out of `BUILTIN_METRICS` because its first use downloads about one gigabyte of weights into `models/dreamsim` and because its default configuration, an ensemble of three backbones, needs three forward passes per image and thus six per slice pair. A registry therefore contains DreamSim only when `DREAMSIM` or a specification from `dreamsim_spec()` is passed explicitly, which keeps this cost visible in the call.

The builder `dreamsim_spec()` accepts only keyword arguments. The argument `dreamsim_type` selects the backbones, `pretrained` chooses between the DreamSim weights fine-tuned on human similarity judgments (`True`, default) and the raw backbones, `device` overrides the device of the framework (default `None`), `cache_dir` sets the weight directory (default `models/dreamsim`), `normalize_embeds` normalizes the embeddings to unit length before the distance is taken (default `True`), `use_patch_model` adds dense patch features to the global embedding (default `False`), and `name` overrides the derived metric name. The following table lists the valid values of `dreamsim_type`.

| `dreamsim_type` | Backbones | Patch model available |
|---|---|---|
| `ensemble` (default) | DINO ViT-B/16, CLIP ViT-B/32 and OpenCLIP ViT-B/32, embeddings concatenated | No |
| `dino_vitb16` | DINO ViT-B/16 | Yes |
| `clip_vitb32` | CLIP ViT-B/32 | No |
| `open_clip_vitb32` | OpenCLIP ViT-B/32 | No |
| `dinov2_vitb14` | DINOv2 ViT-B/14 | Yes |
| `synclr_vitb16` | SynCLR ViT-B/16 | No |

A single backbone costs about a third of the ensemble and agrees slightly less with human judgments. Scores of different configurations lie on different scales and are not compared with each other. An unknown type and a patch model for a type without patch variant both raise a `ValueError` when the specification is built.

The metric name is derived from every argument that changes the score. The type is appended unless it is `ensemble`, followed by `patch` for the patch model, `scratch` for `pretrained=False` and `rawembeds` for `normalize_embeds=False`, which yields names such as `dreamsim_dino_vitb16`, `dreamsim_dino_vitb16_patch`, `dreamsim_scratch` and `dreamsim_rawembeds`. The arguments `device` and `cache_dir` do not change the name, so two specifications that differ only in these arguments need an explicit `name` to appear side by side in one registry. Only the default name `dreamsim` has a dedicated field in the record (`ImageEvaluatorRecord`) and counts as built in. Every other configuration is stored like a user-registered metric and appears as an additional column after the fixed columns. Building a specification loads no weights, so the following example runs without any download.

```python
from iqaevaluator.metrics import dreamsim_spec

configurations = (
    DREAMSIM,
    dreamsim_spec(dreamsim_type="dino_vitb16"),
    dreamsim_spec(dreamsim_type="dinov2_vitb14", use_patch_model=True, pretrained=False),
)
for spec in configurations:
    print(spec.name, spec.builtin)

try:
    dreamsim_spec(dreamsim_type="clip_vitb32", use_patch_model=True)
except ValueError as error:
    print(error)
```

```text
dreamsim True
dreamsim_dino_vitb16 False
dreamsim_dinov2_vitb14_patch_scratch False
use_patch_model is only available for dino_vitb16 and dinov2_vitb14, not for 'clip_vitb32'
```

The following example scores one pair of images in the Portable Network Graphics (PNG) format with Peak Signal-to-Noise Ratio (PSNR) and the single-backbone configuration `dino_vitb16`. The first call loads the weights from `models/dreamsim` or downloads them if they are missing.

```python
from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import load_pair

registry = MetricRegistry(PSNR, dreamsim_spec(dreamsim_type="dino_vitb16"))
image, target = load_pair(Path("data/png/generated/case01.png"), Path("data/png/reference/case01.png"))
records = build_evaluator(image, target, registry, mode="slice").run_evaluation()
result = EvaluationResult.from_records(records, registry)
print(result.to_frame()[["image_id", "psnr", "dreamsim", "dreamsim_dino_vitb16"]].round(3).to_string())
```

```text
Using cached models/dreamsim
      image_id    psnr dreamsim  dreamsim_dino_vitb16
0  case01_s000  27.543     None                 0.158
```

The field `dreamsim` stays empty because the default configuration was not registered, and the score of the variant appears in its own column. Like the other metrics with `rgb` channels, DreamSim receives three channels, the color channels of a color image or the single channel of a grayscale image repeated three times, and it resizes the slice to 224 by 224 pixels before it computes the embeddings.

## Configurable Segmentation Metrics

The constants in `SEGMENTATION_METRICS` use the default parameters of their metrics. The builders return a specification with changed parameters and forward keyword arguments of the MONAI metrics unchanged. The following table lists the parameters that are most often changed.

| Builder call | Effect |
|---|---|
| `hausdorff95_metric(percentile=None)` | Plain Hausdorff distance (maximum) instead of the 95th percentile |
| `normalized_surface_dice_metric(class_thresholds=[2.0])` | Tolerance of two units instead of one |
| `boundary_iou_metric(dilation_ratio=0.05)` | Boundary band of 5 % of the image diagonal instead of 2 % |
| `panoptic_quality_metric(match_iou_threshold=0.3)` | Instances count as matched above an intersection over union of 0.3 instead of 0.5 |

The unit of the tolerance of `normalized_surface_dice_metric` is one voxel in slice mode and one millimetre in volume mode, as described in [Scoring Modes](Scoring-Modes). A builder keeps the metric name of its constant, so `hausdorff95_metric(percentile=None)` still produces the column `hausdorff95`. Registering it next to `HAUSDORFF95` in the same registry replaces the first specification, which means that only one variant of a metric is evaluated per registry. The following example compares both variants on the same pair of masks in two separate runs, loaded with the normalization strategy `Mask()` described in [Segmentation Evaluation](Segmentation-Evaluation).

```python
from iqaevaluator.metrics import HAUSDORFF95
from iqaevaluator.normalization import Mask
from iqaevaluator.segmentation_metrics.monai_metrics import hausdorff95_metric

for spec in (HAUSDORFF95, hausdorff95_metric(percentile=None)):
    mask_registry = MetricRegistry(spec)
    predicted, reference = load_pair(Path("data/masks/predicted/subject01_seg.nii.gz"),
                                     Path("data/masks/reference/subject01_seg.nii.gz"), Mask())
    records = build_evaluator(predicted, reference, mask_registry, mode="volume").run_evaluation()
    masks = EvaluationResult.from_records(records, mask_registry)
    print(masks.to_frame()[["image_id", "scoring", "hausdorff95"]].round(3).to_string())

replaced = MetricRegistry(HAUSDORFF95)
replaced.register(hausdorff95_metric(percentile=None))
print([spec.name for spec in replaced.specs], replaced.specs[0] is HAUSDORFF95)
```

```text
        image_id scoring  hausdorff95
0  subject01_seg  volume        2.546
        image_id scoring  hausdorff95
0  subject01_seg  volume          2.7
['hausdorff95'] False
```

The plain Hausdorff distance is never smaller than its 95th percentile, because it reports the largest boundary distance instead of the 95th percentile of all boundary distances. Both values are in millimetres, because volume mode passes the voxel spacing of the file.

Earlier versions of the MONAI builders accepted the arguments `threshold` and `label` for binarization. The builders now reject both with a `TypeError`, because binarization is the task of the loader and is controlled by `Mask()`, and `Mask(label=k)` selects one class of a label map.

```python
try:
    hausdorff95_metric(threshold=0.5)
except TypeError as error:
    print(error)
```

```text
hausdorff95_metric() no longer takes 'threshold': binarization is decided by the loader — load masks with normalization.Mask() (Mask(label=k) selects one class).
```

## Filtering by Scoring Mode

Not every metric supports both scoring modes. Only `psnr`, `ssim` and the 11 segmentation metrics support volume mode, and every metric supports slice mode. The method `select(mode)` of the registry returns the applicable specifications and a list of `SkippedMetric` entries with the name and the reason of each excluded metric. It prints nothing and raises nothing, so the caller decides how excluded metrics are reported. The function `run()` of [Quick Start](Quick-Start#evaluating-a-directory) calls it once per run, prints one line per excluded metric and evaluates only the applicable ones. The following example performs the same steps for one volume in volume mode with PSNR, Learned Perceptual Image Patch Similarity (LPIPS) and the Natural Image Quality Evaluator (NIQE). No target is given, so PSNR is applicable but stays empty.

```python
from iqaevaluator.image_loader import ImageLoader

registry = MetricRegistry(PSNR, LPIPS, NIQE)
applicable, skipped = registry.select("volume")
print([spec.name for spec in applicable], [item.name for item in skipped])
for item in skipped:
    print(f"skipped {item.name}: this metric {item.reason}")

volume_registry = MetricRegistry(*applicable)
volume = ImageLoader(Path("data/reference/subject01_t1.nii.gz"))
records = build_evaluator(volume, None, volume_registry, mode="volume").run_evaluation()
volume_result = EvaluationResult.from_records(records, volume_registry)
print(volume_result.to_frame()[["image_id", "mode", "scoring", "psnr", "lpips", "niqe"]].to_string())
```

```text
['psnr'] ['lpips', 'niqe']
skipped lpips: this metric compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body
skipped niqe: this metric compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body
       image_id          mode scoring  psnr lpips  niqe
0  subject01_t1  no_reference  volume  None  None  None
```

All 16 image quality metrics of `BUILTIN_METRICS` without volume support and DreamSim share this one reason text. It also applies to the signal-based and statistical metrics such as NIQE, although they use no neural network, and in their case it stands for an implementation that accepts only two-dimensional images. When no registered metric can serve the chosen mode, the list of applicable specifications is empty. The evaluators accept an empty registry and return rows without metric values, so a study that must not run without metrics checks this list before it loads the first file.

```python
applicable, skipped = MetricRegistry(LPIPS).select("volume")
print(applicable, [item.name for item in skipped])
```

```text
[] ['lpips']
```

[Scoring Modes](Scoring-Modes) explains the difference between the two modes and why scores of the two modes are not compared with each other.
