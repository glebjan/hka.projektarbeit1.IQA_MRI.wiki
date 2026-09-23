# Normalization

This page describes how raw intensities are mapped onto the value range that the metrics expect. It explains the single mapping shared by all strategies, the available normalization strategies, the coupling of the input to the intensity range of the target, the columns that record the scaling in every result row, the detection of empty slices and the implementation of a custom strategy. [Loading Images](Loading-Images) describes how files are decoded before this step.

## Why the Loader Normalizes

Every metric backend of the framework (pyiqa, DreamSim and MONAI) takes `float32` input in the range [0, 1] and converts it internally to the scale it needs, for example by multiplying by 255 or by applying the statistics of the network it was trained with. None of the backends normalizes an image on its own. Medical images, however, arrive in arbitrary units, such as the scanner-dependent intensities of a magnetic resonance image or Hounsfield units of a computed tomography image, so the loader has to decide which raw interval corresponds to [0, 1]. This decision is the normalization strategy (`Normalizer`) of a run, and it influences every score. It is passed to `ImageLoader` and `load_pair()` as the argument `normalizer` and defaults to `MinMax()`.

## The Mapping

Every strategy that scales an image only chooses an interval `IntensityRange(lo, hi)`. The mapping of a raw value `x` onto [0, 1] is the same for all of them and exists in one place, the function `scale()` in `iqaevaluator.normalization`.

```text
clip((x - lo) / (hi - lo), 0, 1)
```

Values below `lo` become 0, and values above `hi` become 1. No epsilon is added to the denominator, so the upper end of the range maps exactly to 1. The following example applies `scale()` to a small array with the range 0 to 100.

```python
import numpy as np
from iqaevaluator.normalization import IntensityRange, scale

raw = np.array([[[0, 50, 100, 150]]], dtype=np.int16)
print(scale(raw, IntensityRange(0, 100)).tolist())
```

```text
[[[0.0, 0.5, 1.0, 1.0]]]
```

The value 150 lies above the range and is clipped to 1. A range whose lower bound exceeds its upper bound raises a `ValueError`. A range with `lo` equal to `hi` cannot be scaled. In that case `scale()` prints a warning and keeps the values, clipped to [0, 1]. The warning reads `constant image` when every voxel has the same value and `degenerate range` when the range collapsed although the image is not constant, for example when a constant target hands its range to a non-constant input.

```python
flat = np.full((1, 2, 2), 3.0, dtype=np.float32)
print(scale(flat, IntensityRange(3.0, 3.0), label="flat.nii.gz").tolist())
```

```text
[flat.nii.gz] constant image: every voxel is 3. Kept as 1 instead of scaled, so a filled mask stays filled.
[[[1.0, 1.0], [1.0, 1.0]]]
```

## Strategies

The module `iqaevaluator.normalization` provides five strategies. The following table lists each strategy with the range it maps onto [0, 1], its rule for empty slices, the name it writes into the result table and its intended use.

| Strategy | Range | Empty-slice rule | Report name | Use |
|---|---|---|---|---|
| `MinMax()` | Minimum and maximum of the image | Heuristic `sparse_slices` | `minmax` | Default for intensity images |
| `Percentile(lower=0.5, upper=99.5)` | Robust percentiles of the image, with a fallback to the extremes when the span collapses | Heuristic `sparse_slices` | `percentile_0.5_99.5` | Opt-in for images with outlier voxels, changes every score |
| `FixedRange(range, name)` | A given `IntensityRange` | Heuristic `sparse_slices` | The given name | Used internally by `load_pair()` to put the input on the scale of the target |
| `Mask(label=None, threshold=0.5)` | None, the image is binarized | Exact count of foreground voxels | `mask` or `mask_label_<k>` | Segmentation masks |
| `Raw()` | None, values and data type are kept | Heuristic `sparse_slices` | `raw` | Instance maps only |

`MinMax()` uses the full range of each image and is the behavior of every run that does not choose otherwise. `Percentile()` takes the 0.5th and 99.5th percentiles, so a single bright spike voxel no longer compresses the rest of the image into a small part of [0, 1]. The bounds are configurable, must satisfy `0 <= lower < upper <= 100` and appear in the name, as in `percentile_1_99`. When the foreground of an image is rarer than the percentiles allow for, as for a small lesion in a large field of view, both percentiles fall on the background and the span collapses to zero. `Percentile()` then falls back to the extremes of the image, so a sparse image is scaled instead of binarized. Because `Percentile()` changes every score, including Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM), its results are comparable only with runs that used the same percentiles. `FixedRange()` ignores the data and uses the range it was given, and `FixedRange(None)` behaves like `Raw()`.

`Mask()` binarizes label maps and probability maps at load time and produces a tensor with exactly the values 0 and 1. `Mask(label=k)` keeps only the label `k` of a multi-class map. [Segmentation Evaluation](Segmentation-Evaluation) describes the binarization rules. `Raw()` neither scales nor converts, so an integer instance map keeps its instance identifiers for the panoptic quality metric. It is not intended for segmentation masks, which belong to `Mask()`.

The function `normalizer_from_name()` builds a strategy with default parameters from one of the names in `NORMALIZER_NAMES`, so that a configuration file or a command-line tool of a study can select a strategy by name.

```python
from iqaevaluator.normalization import NORMALIZER_NAMES, normalizer_from_name

print(list(NORMALIZER_NAMES))
strategy = normalizer_from_name("percentile")
print(strategy, strategy.name)
```

```text
['minmax', 'percentile', 'raw', 'mask']
Percentile(lower=0.5, upper=99.5) percentile_0.5_99.5
```

An unknown name raises a `ValueError` that lists the valid names. `FixedRange` has no name in this mapping, because its range is always decided by other code.

## Coupling to the Target Range

Scaling input and target independently, each by its own extremes, would hide a uniform deviation in brightness or contrast. A prediction that is 10 % too bright everywhere would be mapped onto the same [0, 1] as the target and would look identical to it. The function `load_pair()` therefore scales the target first with the chosen strategy and passes the resulting range to the input as `FixedRange` under the name of that strategy. Input values outside the range of the target are clipped to 1 or 0, so an overshoot remains visible as a difference in the scores. This follows the convention of the fastMRI benchmark, in which the data range of a comparison comes from the reference. The input volume in `data/generated/model_b` is about 10 % brighter than its target and carries additional noise.

```python
from pathlib import Path
from iqaevaluator.image_loader import load_pair
from iqaevaluator.normalization import MinMax

inp, tgt = load_pair(Path("data/generated/model_b/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"))
print(tgt.normalizer)
print(inp.normalizer)
print(inp.raw_range)
```

```text
MinMax(name='minmax')
FixedRange(range=IntensityRange(lo=0.0, hi=1254.0), name='minmax')
IntensityRange(lo=0.0, hi=1461.0)
```

The input reaches up to 1461, while the target range ends at 1254, so the brightest input voxels are clipped. Under `Mask()` and `Raw()` the target yields no range, and both sides are loaded independently with the chosen strategy. Under `Mask()`, a 0/1 prediction mask and a 0/255 reference mask are therefore binarized to the same values. Without a target, the input is scaled on its own range.

Scaling applies to the whole volume, never to a single slice. The tensor of one slice therefore depends on the rest of its volume, and the slice rows of one volume are not independent samples.

A color image is scaled with one range for all three channels. `MinMax()` and `Percentile()` determine a single `lo` and a single `hi` from all values of the image, so `scale_lo` and `scale_hi` remain single numbers. A range per channel would stretch each channel to [0, 1] on its own and remove a color cast, which is exactly the deviation a comparison of color images is meant to detect. When `load_pair()` compares a color image with a grayscale image on luma, the range of the target is taken from its luma ([Loading Images](Loading-Images#color-images)).

## Logged Columns

Every result row records how its values were scaled, so that a score can be traced back to its normalization. The following table lists the normalization columns of the result table.

| Column | Content |
|---|---|
| `normalization` | Name of the normalization strategy of the run |
| `scale_lo`, `scale_hi` | Bounds of the range mapped onto [0, 1], taken from the target in a Full-Reference (FR) evaluation and empty under `Mask()` and `Raw()` |
| `input_min`, `input_max` | Raw extremes of the input before normalization |

In an FR evaluation, `input_max` greater than `scale_hi` indicates that the input exceeds the range of the target and was clipped, and `input_min` smaller than `scale_lo` indicates the same at the lower end. The following example evaluates the brighter volume of `model_b` against its target with PSNR and SSIM under the default strategy and prints one slice.

```python
from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.metrics import PSNR, SSIM, MetricRegistry

registry = MetricRegistry(PSNR, SSIM)
columns = ["image_id", "normalization", "scale_lo", "scale_hi", "input_min", "input_max", "psnr", "ssim"]


def score_model_b(normalizer):
    image, target = load_pair(Path("data/generated/model_b/subject01_t1.nii.gz"),
                              Path("data/reference/subject01_t1.nii.gz"), normalizer)
    records = build_evaluator(image, target, registry, mode="slice").run_evaluation()
    return EvaluationResult.from_records(records, registry).to_frame()


row = score_model_b(MinMax()).iloc[[5]]
print(row[columns].round(3).to_string())
print(bool(row["input_max"].iloc[0] > row["scale_hi"].iloc[0]))
```

```text
            image_id normalization  scale_lo  scale_hi  input_min  input_max    psnr   ssim
5  subject01_t1_s005        minmax       0.0    1254.0        0.0     1461.0  25.241  0.617
True
```

The same pair under `Percentile()` records a different name and a smaller range, because the 99.5th percentile of the target lies below its maximum. Every score of the row changes accordingly.

```python
from iqaevaluator.normalization import Percentile

print(score_model_b(Percentile()).iloc[[5]][columns].round(3).to_string())
```

```text
            image_id        normalization  scale_lo  scale_hi  input_min  input_max    psnr   ssim
5  subject01_t1_s005  percentile_0.5_99.5       0.0    1177.0        0.0     1461.0  24.734  0.598
```

PSNR drops from 25.241 to 24.734 and SSIM from 0.617 to 0.598 for the same pair of images. Scores from runs with different strategies are therefore not comparable, and the column `normalization` identifies the strategy of each row.

## Empty Slices

Each strategy also decides which slices carry nothing worth scoring. In slice mode, a slice is skipped and marked with `is_empty` only when it is empty in the input and, if a target is present, also in the target ([Core Concepts](Core-Concepts#data-flow)). A slice that is empty on one side only is scored, because it represents a real failure of the input.

`Mask()` counts foreground voxels, so a slice is empty exactly when it contains no foreground voxel. All other shipped strategies use the heuristic `sparse_slices()`, which judges the raw intensities of the whole volume. For a color image the loader passes the luma of the raw channels, so the thresholds of the heuristic keep the meaning they have for grayscale images. It measures the span between the 0.5th and 99.5th percentiles of the volume, independent of the bounds of a `Percentile` strategy, so that a single spike voxel cannot shrink the span. A slice is empty when its standard deviation is below 0.1 % of that span, or when its mean lies less than 0.1 % of the span above the lower percentile of the volume. The second criterion also marks a slice whose intensities fluctuate but stay at the floor of the volume on average. When the foreground occupies less than 0.5 % of the volume, the percentile span collapses to zero, the extremes of the volume are used instead and only the standard deviation criterion applies, because the mean of a slice in such a sparse image lies close to the floor by construction. In a constant volume every slice counts as empty.

```python
from iqaevaluator.normalization import sparse_slices

print(sparse_slices(tgt.raw).nonzero().flatten().tolist())
print(sparse_slices(inp.raw).nonzero().flatten().tolist())
```

```text
[0, 11]
[]
```

Slices 0 and 11 are empty in the target, but the noise of the `model_b` input fills them, so none of its slices counts as empty. These slices are empty on one side only, so in slice mode they are scored and not marked with `is_empty`.

## Custom Strategies

A custom strategy is any object with the attribute `name` and the methods `range_of`, `apply` and `empty_slices`, as defined by the protocol `Normalizer`. The method `range_of(raw)` returns the `IntensityRange` mapped onto [0, 1] or `None` when nothing is scaled, `apply(raw, source=...)` returns a tensor of the shape it receives, `(D, H, W)` for a grayscale image and `(D, H, W, 3)` for a color image, and `empty_slices(raw)` returns one Boolean flag per slice of a grayscale array. The loader moves the channel axis itself and hands `empty_slices` the luma of a color image, so a strategy works elementwise and needs no knowledge of channels. The argument `source` carries the file name for messages. The helper functions `scale()` and `sparse_slices()` let a strategy reuse the shared mapping and the shipped heuristic for empty slices. The following strategy maps the interval of three standard deviations around the mean of the image onto [0, 1].

```python
from dataclasses import dataclass
from iqaevaluator.normalization import Normalizer

@dataclass(frozen=True)
class ZScoreClip:
    name: str = "zscore_clip"

    def range_of(self, raw):
        mean, std = float(raw.mean()), float(raw.std())
        return IntensityRange(mean - 3 * std, mean + 3 * std)

    def apply(self, raw, *, source):
        return scale(raw, self.range_of(raw), label=source)

    def empty_slices(self, raw):
        return sparse_slices(raw)

print(isinstance(ZScoreClip(), Normalizer))
print(score_model_b(ZScoreClip()).iloc[[5]][columns].round(3).to_string())
```

```text
True
            image_id normalization  scale_lo  scale_hi  input_min  input_max    psnr   ssim
5  subject01_t1_s005   zscore_clip  -880.204  1389.009        0.0     1461.0  30.201  0.866
```

The check with `isinstance()` succeeds without inheritance, because `Normalizer` is a runtime-checkable protocol. The column `normalization` carries the name of the custom strategy, also for the input, which `load_pair()` loads as `FixedRange` under that name. The range in `scale_lo` and `scale_hi` stems from the target. Its lower bound of -880.204 lies below the smallest raw value of 0, which is permitted because `scale()` only requires `lo <= hi`, so the background is mapped to a value above 0. [Extending the Framework](Extending-the-Framework) places custom strategies among the other extension points.
