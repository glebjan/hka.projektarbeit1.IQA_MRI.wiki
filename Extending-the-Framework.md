# Extending the Framework

This page describes the three extension paths of the framework. A custom metric is registered with `register_metric()` or described by a hand-built metric specification (`MetricSpec`), a further backend is connected through an adapter that satisfies the metric protocol, and a custom normalization strategy implements the protocol `Normalizer`. None of the three paths changes the evaluators, the record (`ImageEvaluatorRecord`) or the result object `EvaluationResult`. The custom strategy is documented in [Normalization](Normalization#custom-strategies) and not repeated here. The following table lists the paths with their entry points.

| Extension | Entry point | Result |
|---|---|---|
| Custom metric | `MetricRegistry.register_metric()` or a hand-built `MetricSpec` | One additional column in the result table, named after the metric |
| Backend adapter | A class that satisfies `Metric` and translates the tensor batch for a third-party function | Registered like a custom metric |
| Normalization strategy | An object with `name`, `range_of`, `apply` and `empty_slices` | Passed as `normalizer` to `ImageLoader` or `load_pair()` |

## The Metric Protocol

A metric is any object that can be called as `__call__(input, target=None)` and returns a sequence of floats with one score per sample. The protocol `Metric` in `iqaevaluator.metric_spec` is runtime-checkable and demands no base class, so a plain class with the right call signature satisfies it, as do the shipped adapters for pyiqa, DreamSim and MONAI. In slice mode the evaluator hands the metric a batch of up to 32 slices with the shape `(N, C, H, W)` as `float32` in [0, 1], where `C` is 1 for `channels="gray"` and 3 for `channels="rgb"` ([Loading Images](Loading-Images#tensor-contract)). A color image reaches a `gray` metric as its luma and an `rgb` metric with its color channels ([Metric Catalog](Metric-Catalog#channels)). The argument `target` carries the batch of target slices for a Full-Reference (FR) metric and is `None` for a No-Reference (NR) metric. In volume mode the metric receives one sample with the shape `(1, C, D, H, W)` and returns a sequence of length one. The metric never sees absolute intensities, because the normalization strategy of the run has already mapped the images onto [0, 1] ([Normalization](Normalization)).

<!-- example: norun -->
```python
class Metric(Protocol):
    def __call__(self, input: torch.Tensor, target: Optional[torch.Tensor] = None) -> Sequence[float]: ...
```

## Registering a Metric

The method `register_metric()` of the registry wraps a metric object in a specification with `builtin=False` and adds it to the registry. Its scores are stored in the field `extra` of every record and appear as a column named after the metric, placed after the fixed columns ([Results and Reports](Results-and-Reports#columns)).

<!-- example: norun -->
```python
registry.register_metric(
    name, metric, *,
    direction,                 # "higher_is_better", "lower_is_better" or "not_ranked"
    reference,                 # True for an FR metric, False for an NR metric
    channels="rgb",            # "gray" for (N, 1, H, W), "rgb" for (N, 3, H, W)
    volume_factory=None,       # callable taking the voxel spacing, returns a Metric for volume mode
    volume_reason=REASON_NO_VOLUME_IMPL,
)
```

The arguments after `metric` are keyword-only. The default of `channels` is `rgb`, so a metric that expects a single channel passes `channels="gray"` explicitly. Otherwise it receives three channels, the color channels of a color image or the single channel of a grayscale image repeated three times. Without `volume_factory` the metric serves slice mode only, and `volume_reason` is the text shown when a run in volume mode skips it, by default `has no volumetric implementation`. The following example defines the NR metric `MeanIntensity`, which returns the mean of every normalized slice, registers it and evaluates the volumes in `data/reference` with it through the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory), which this page defines in its first example. The check with `isinstance()` succeeds without inheritance.

```python
from pathlib import Path
from typing import Optional, Sequence

import torch

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import ImageLoader, find_matching_target, list_images, load_pair
from iqaevaluator.metrics import PSNR, Metric, MetricRegistry
from iqaevaluator.normalization import MinMax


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


class MeanIntensity:
    def __call__(self, input: torch.Tensor, target: Optional[torch.Tensor] = None) -> Sequence[float]:
        return input.mean(dim=(1, 2, 3)).tolist()

print(isinstance(MeanIntensity(), Metric))
registry = MetricRegistry()
registry.register_metric("mean_intensity", MeanIntensity(), direction="higher_is_better", reference=False, channels="gray")
spec = registry.specs[0]
print(spec.builtin, spec.channels, spec.volume_mode)
result = run(Path("data/reference"), registry=registry)
df = result.to_frame()
print(list(df.columns)[-3:])
print(df[["image_id", "is_empty", "mean_intensity"]].head(3).round(3).to_string())
```

```text
True
False gray ModeUnsupported(reason='has no volumetric implementation')
['piqe', 'ilniqe', 'mean_intensity']
            image_id  is_empty  mean_intensity
0  subject01_t1_s000      True             NaN
1  subject01_t1_s001     False           0.075
2  subject01_t1_s002     False           0.186
```

The column `mean_intensity` follows the last built-in column `ilniqe`. Empty slices are not passed to the metric and keep an empty value, exactly as for the built-in metrics.

## Volume Support

A metric that can score a whole volume passes `volume_factory`, a callable that receives the voxel spacing of the image as a tuple `(depth, height, width)` in millimeters, or `None` when the file has no spacing, and returns a metric for the shape `(1, C, D, H, W)`. Surface-distance metrics use the spacing, other metrics ignore it. The following example defines the FR metric Mean Absolute Error (MAE) once for batches of slices and once for a volume, registers both under one name and evaluates the volumes of `model_a` in both modes, printing the rows of the first volume.

```python
class MeanAbsoluteError:
    def __call__(self, input, target=None):
        return (input - target).abs().mean(dim=(1, 2, 3)).tolist()

class VolumeMAE:
    def __call__(self, input, target=None):
        return (input - target).abs().mean(dim=(1, 2, 3, 4)).tolist()

registry = MetricRegistry(PSNR)
registry.register_metric("mae", MeanAbsoluteError(), direction="lower_is_better", reference=True, channels="gray",
                         volume_factory=lambda spacing: VolumeMAE())
per_slice = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry)
print(per_slice.to_frame()[["image_id", "scoring", "psnr", "mae"]].head(3).round(4).to_string())
whole = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry, mode="volume")
print(whole.to_frame()[["image_id", "scoring", "psnr", "mae"]].head(1).round(4).to_string())
```

```text
            image_id scoring     psnr     mae
0  subject01_t1_s000   slice      NaN     NaN
1  subject01_t1_s001   slice  31.2989  0.0069
2  subject01_t1_s002   slice  29.2802  0.0119
       image_id scoring     psnr     mae
0  subject01_t1  volume  29.5443  0.0115
```

The volume value 0.0115 is the mean over all voxels of the stack including the two empty slices, whereas the mean of the ten per-slice values is 0.0138, because every slice counts equally there. The two modes therefore yield different numbers for the same pair, as for every metric ([Scoring Modes](Scoring-Modes#comparability)).

## Hand-Built Specifications

A metric specification can also be constructed directly. This is the path for a metric whose instance is expensive to build, because the factory in `ModeSupport` runs only when the metric is first needed and the registry caches the instance for the same name, scoring mode and spacing. The method `register_metric()` in contrast takes an already built instance. The following example builds a specification for a slice-only metric with a factory that prints when it runs, evaluates two volumes with 20 scored slices and shows that the factory ran once.

```python
from iqaevaluator.metrics import MetricSpec, ModeSupport, ModeUnsupported

class Contrast:
    def __call__(self, input, target=None):
        return input.flatten(1).std(dim=1).tolist()

def build_contrast():
    print("building Contrast")
    return Contrast()

CONTRAST = MetricSpec("contrast", "not_ranked", False, "gray",
                      slice_mode=ModeSupport(build_contrast),
                      volume_mode=ModeUnsupported("needs 2D input"),
                      builtin=False, description="standard deviation of the normalized slice")
registry = MetricRegistry(PSNR, CONTRAST)
print("registry built")
result = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry)
df = result.to_frame()
print(df[["image_id", "psnr", "contrast"]].iloc[[1, 13]].round(3).to_string())
print(df["contrast"].notna().sum())
```

```text
registry built
building Contrast
             image_id    psnr  contrast
1   subject01_t1_s001  31.299     0.182
13  subject02_t1_s001  31.167     0.185
20
```

The positional fields are `name`, `direction`, `reference` and `channels`, followed by `slice_mode` and `volume_mode`, each either `ModeSupport(factory)` or `ModeUnsupported(reason)`. The factory for `slice_mode` takes no argument, the factory for `volume_mode` takes the spacing. The field `builtin` must be `False` for a metric without a dedicated record field, and `description` and `domain` are documentation. The specification is a frozen dataclass, so a changed configuration is a new instance. In volume mode the reason text is shown verbatim, and because `run()` passes on only the applicable metrics, the frame of that run has no `contrast` column.

```python
whole = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry, mode="volume")
print("contrast" in whole.to_frame().columns)
```

```text
skipped contrast: this metric needs 2D input
False
```

## Backend Adapters

A further metric library is connected through an adapter, a class that satisfies the protocol and translates the tensor batch into the arguments of the third-party function and its return value into a list of floats. The evaluator never learns which library is behind the adapter, in the same way that it does not know pyiqa exists behind `PyIQAMetric`. The following adapter wraps the sharpness measure `blur_effect` of scikit-image, which takes one two-dimensional array and returns a value between 0 (sharp) and 1 (blurred). The adapter selects the single gray channel, moves the batch to the central processing unit (CPU) as a NumPy array and calls the function once per slice.

```python
from skimage.measure import blur_effect

class SkimageBlur:
    def __init__(self, h_size: int = 11):
        self.h_size = h_size

    def __call__(self, input, target=None):
        images = input[:, 0].detach().cpu().numpy()
        return [float(blur_effect(image, h_size=self.h_size)) for image in images]

registry = MetricRegistry()
registry.register_metric("blur", SkimageBlur(), direction="lower_is_better", reference=False, channels="gray")
result = run(Path("data/generated/model_a"), registry=registry)
print(result.to_frame()[["image_id", "is_empty", "blur"]].head(3).round(3).to_string())
```

```text
            image_id  is_empty   blur
0  subject01_t1_s000      True    NaN
1  subject01_t1_s001     False  0.588
2  subject01_t1_s002     False  0.568
```

An adapter for a library that expects a batch, such as a PyTorch model, passes the tensor through unchanged, moves it to the device of the model and converts the result with `.tolist()`. An adapter for a library that expects integer images rescales the [0, 1] batch itself, because the framework does not undo its normalization.

## Failures in Custom Metrics

An exception inside a custom metric does not abort the run. The evaluator catches it, prints `[<path>] metric '<name>' batch failed:` followed by the message and leaves the value of that metric empty for every slice of the batch, while the other metrics and the other batches keep their values ([Core Concepts](Core-Concepts#fault-tolerance)). The following metric imitates an implementation that needs at least 12 samples per call. It is evaluated together with `MeanIntensity` on the three volumes of `model_b`, of which the unpaired scan has ten non-empty slices.

```python
class MinimumBatch:
    def __call__(self, input, target=None):
        if input.shape[0] < 12:
            raise ValueError(f"needs at least 12 slices per batch, got {input.shape[0]}")
        return input.amax(dim=(1, 2, 3)).tolist()

registry = MetricRegistry()
registry.register_metric("mean_intensity", MeanIntensity(), direction="higher_is_better", reference=False, channels="gray")
registry.register_metric("minimum_batch", MinimumBatch(), direction="not_ranked", reference=False, channels="gray")
result = run(Path("data/generated/model_b"), registry=registry)
df = result.to_frame()
volume = df.image_id.str.replace(r"_s\d+$", "", regex=True)
print(df[~df.is_empty].groupby(volume)[["mean_intensity", "minimum_batch"]].count().to_string())
```

```text
[data/generated/model_b/unpaired_scan.nii.gz] metric 'minimum_batch' batch failed: needs at least 12 slices per batch, got 10
               mean_intensity  minimum_batch
image_id
subject01_t1               12             12
subject02_t1               12             12
unpaired_scan              10              0
```

The failed batch covers all ten scored slices of the unpaired scan, so `minimum_batch` has no value there, while `mean_intensity` is complete for every volume. In volume mode the message reads `metric '<name>' failed` and the single value of the volume stays empty. An empty value in the table does not distinguish a failure from a metric that was not registered, so the printed output of the run is the place to look ([Troubleshooting](Troubleshooting)).

## Rules for Metric Authors

A metric returns exactly `N` values for a batch of `N` samples, in batch order, because the evaluator pairs the values with the slice indices by position and a shorter sequence silently leaves the last slices empty. A metric respects its `reference` flag. An FR metric receives the target and may rely on it, whereas an NR metric receives `None` and must not touch it. A metric keeps no state between calls that could change its scores, or caches only what is constant, such as a loaded model, because the registry reuses one instance for every batch and every file of the run. A metric that loads weights does so on first call and not in `__init__`, as `PyIQAMetric` does, or is described by a hand-built specification with a factory, so that building the registry stays cheap and the cost arises only when the metric is computed. A metric moves its computation to the device of the input tensor, which the evaluator has already placed on `DEVICE`. A metric that needs a fixed input size resizes internally, as DreamSim does, because the framework performs no resampling.

## Custom Normalization Strategies

A custom normalization strategy provides `name`, `range_of`, `apply` and `empty_slices`, is passed as `normalization=` and needs no registration. Its name appears in the column `normalization` of every row. [Normalization](Normalization#custom-strategies) shows the complete example `ZScoreClip`.
