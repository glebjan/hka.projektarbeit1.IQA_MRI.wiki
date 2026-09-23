# Core Concepts

This page introduces the terms and building blocks behind every evaluation. It explains the roles of input and target, the components of the framework and their responsibilities, the registry that holds the metrics of a run, the path of an evaluation from a pair of files to the result table, and the behavior of a run when a metric or a file fails. [Quick Start](Quick-Start) shows the same concepts in a first run.

## Input and Target

The input is the image or volume under evaluation, typically the output of a generative model or a reconstruction. The target is the reference image the input is compared with. Full-Reference (FR) metrics such as Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM) require a target, while No-Reference (NR) metrics such as the Natural Image Quality Evaluator (NIQE) assess the input on its own.

Whether a target is present is decided per input file, not per run. With a target, both kinds of metrics are computed and every row carries the value `full_reference` in the column `mode`. Without a target, the evaluators skip every metric whose specification declares a reference requirement, compute only the NR metrics and set `mode` to `no_reference`. A registry may therefore mix FR and NR metrics, and the FR columns stay empty for inputs without a target. Segmentation metrics also compare two images and behave like FR metrics in this respect, with a predicted mask as input and a reference mask as target ([Segmentation Evaluation](Segmentation-Evaluation)).

## Components

The framework consists of a small number of components, each with one responsibility, and none of them depends on the internal details of another. The following table lists the components with their responsibility and the module that defines them. All modules lie in the package `iqaevaluator` under `src/iqaevaluator`.

| Component | Responsibility | Module |
|---|---|---|
| `ImageLoader`, `LoadedImage` | Decode a file into a `(D, H, W)` array, or `(D, H, W, 3)` for a color image, with voxel spacing, and provide the normalized tensor `(D, C, H, W)` and the empty-slice flags on first access | `image_loader.py` |
| `list_images`, `find_matching_target`, `load_pair` | Find the supported files of a directory, pair an input file with a target file by name and load a pair on the intensity scale of the target | `image_loader.py` |
| `Normalizer` | Normalization strategy that decides which intensity range is mapped onto [0, 1] and which slices count as empty | `normalization.py` |
| `MetricSpec`, `Metric` | Static description of one metric (name, direction, reference requirement, number of channels it receives, supported scoring modes) and the protocol every metric implementation satisfies | `metric_spec.py` |
| `MetricRegistry` | Holds the metric specifications of one run and builds metric instances on demand | `metrics.py` |
| `IQAEvaluator`, `VolumeEvaluator`, `build_evaluator` | Compute the registered metrics for one input and its optional target, per slice or per volume, and choose the evaluator for a scoring mode | `iqa_evaluator.py`, `volume_evaluator.py`, `evaluator_factory.py` |
| `ImageEvaluatorRecord` | One flat result row per slice or per volume | `records.py` |
| `EvaluationResult` | Collects the records of a run into a pandas DataFrame, aggregates slice results per volume and writes a report of comma-separated values (CSV) on request | `evaluation_result.py` |

The metric specification (`MetricSpec`) describes a metric without computing it. For each scoring mode it holds either a factory that builds the metric instance or a stated reason why the mode is not supported. The record (`ImageEvaluatorRecord`) has fixed fields for the image identifier, the optional model identifier, the columns `mode` and `scoring`, the slice index, the empty flag, the normalization columns, the number of channels of the input and one field for each of the 18 metrics in `BUILTIN_METRICS` and DreamSim. The segmentation metrics and every user-registered metric are stored in an open field `extra` and appear as additional columns after the fixed ones. [Results and Reports](Results-and-Reports) describes all columns.

The evaluators write no files and only return records. [Normalization](Normalization) describes the strategies, [Scoring Modes](Scoring-Modes) the difference between slice mode and volume mode, and [Extending the Framework](Extending-the-Framework) how further metrics, backends and strategies are added.

## Registry

Each run owns its own registry (`MetricRegistry`). A registry starts empty and contains only the metric specifications passed to it, as in `MetricRegistry(PSNR, SSIM)`. No metric is computed and no model weights are downloaded unless its specification was registered for the run. The registry separates the specifications from a cache of executable metric instances. An instance is built only when it is first needed and is then reused for the same metric name, scoring mode and voxel spacing. Two registries never share specifications or cached instances, so an image quality run and a segmentation run can exist side by side in one process without influencing each other.

The property `specs` returns the registered specifications in registration order, and the property `direction` maps every metric name to `higher_is_better`, `lower_is_better` or `not_ranked`.

```python
from iqaevaluator.metrics import MetricRegistry, PSNR, SSIM, LPIPS

registry = MetricRegistry(PSNR, SSIM, LPIPS)
print([spec.name for spec in registry.specs])
print(registry.direction)
```

```text
['psnr', 'ssim', 'lpips']
{'psnr': 'higher_is_better', 'ssim': 'higher_is_better', 'lpips': 'lower_is_better'}
```

The method `select(mode)` splits the registered specifications into those that can serve a scoring mode and those that cannot, together with the reason. Learned Perceptual Image Patch Similarity (LPIPS) compares two-dimensional images with a neural network, so its specification declares volume mode as unsupported and the registry excludes it from a run in volume mode.

```python
applicable, skipped = registry.select("volume")
print([spec.name for spec in applicable])
print([(item.name, item.reason) for item in skipped])
```

```text
['psnr', 'ssim']
[('lpips', 'compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body')]
```

An empty registry is a valid selection for the evaluators, which then return records without metric values. A study that must not run without metrics checks the list of applicable specifications before it loads the first file. [Selecting Metrics](Selecting-Metrics) shows how a registry is filled for a specific evaluation.

## Data Flow

An evaluation passes through a fixed sequence of steps from a pair of paths to the result table. Before any file is read, the caller determines with `select(mode)` which metrics can serve the chosen scoring mode and builds the registry of the run from the applicable specifications. This order reports excluded metrics before any work is done, because a metric over a whole volume can run for minutes and a late surprise would be expensive. First, every input file is paired with the target file whose name shares the longest prefix with it, as described in [Loading Images](Loading-Images#pairing-inputs-with-targets). An input without a matching target continues as an NR evaluation. Second, the files are loaded and normalized. With a target, `load_pair()` scales the target first and puts the input on the intensity range of the target, so that a uniform deviation in brightness or contrast remains visible in the scores. Without a target, the input is scaled on its own range. Third, `build_evaluator` chooses `IQAEvaluator` for slice mode and `VolumeEvaluator` for volume mode, and the evaluator checks that input and target have the same shape. Fourth, the evaluator computes the applicable metrics and returns one record per slice or one record per volume. In slice mode, slices that are empty in the input and, if a target is present, also in the target are marked with `is_empty` and not scored, and the remaining slices are passed to each metric in batches of up to 32 slices. Finally, the records of all files are collected with `EvaluationResult.from_records()`, which returns them as a DataFrame and writes a CSV report only when `generate_report()` is called. The function `run()` of [Quick Start](Quick-Start#evaluating-a-directory) performs these steps for a directory.

The following example performs the steps for one pair. The argument `source_model` prefixes every image identifier with the name of the model that produced the input.

```python
from pathlib import Path
from iqaevaluator.image_loader import load_pair
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.metrics import MetricRegistry, PSNR, SSIM

registry = MetricRegistry(PSNR, SSIM)
inp, tgt = load_pair(Path("data/generated/model_a/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"))
records = build_evaluator(inp, tgt, registry, mode="slice", source_model="model_a").run_evaluation()
result = EvaluationResult.from_records(records, registry)
print(result.to_frame()[["image_id", "source_model", "slice_index", "is_empty", "psnr", "ssim"]].head(3).round(3).to_string())
```

```text
                    image_id source_model  slice_index  is_empty    psnr   ssim
0  model_a/subject01_t1_s000      model_a            0      True     NaN    NaN
1  model_a/subject01_t1_s001      model_a            1     False  31.299  0.939
2  model_a/subject01_t1_s002      model_a            2     False  29.280  0.891
```

The records of several evaluators can be concatenated into one list before `EvaluationResult.from_records()` is called, and each record keeps its own image identifier.

## Fault Tolerance

A failure affects only the part of the run in which it occurs. When a metric raises an exception on a batch of slices, the evaluator prints `[<path>] metric '<name>' batch failed` followed by the error message, leaves the values of that metric empty for the slices of the batch and continues with the next batch and the next metric. In volume mode the message reads `[<path>] metric '<name>' failed`, and the value of that metric stays empty for the volume. When a whole file cannot be evaluated, for example because input and target differ in shape, the package raises a `ValueError` whose message names the cause, and the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory) prints it with the prefix `[<name>] not evaluated` and continues with the next file. The following example builds the evaluator for a pair whose input has 10 slices while its target has 12.

```python
broken_input, broken_target = load_pair(Path("data/broken/shape/generated/subject01_t1.nii.gz"),
                                        Path("data/broken/shape/reference/subject01_t1.nii.gz"))
try:
    build_evaluator(broken_input, broken_target, registry, mode="slice")
except ValueError as exc:
    print(exc)
```

```text
shape mismatch: input (10, 1, 128, 128) vs target (12, 1, 128, 128) — differing: depth (10 vs 12).
```

The rejected file contributes no rows, and a run over a directory continues with the next file. An empty value in the result table therefore means either that the metric was not registered for the run or that it failed at this position, and only the printed output of the run distinguishes the two cases. [Troubleshooting](Troubleshooting) lists the messages with their causes and remedies.
