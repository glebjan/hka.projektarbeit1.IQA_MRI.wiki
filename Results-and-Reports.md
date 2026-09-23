# Results and Reports

This page describes the result of an evaluation run. It explains the result object `EvaluationResult` and its methods, the columns of the result table, the model identifier `source_model`, the report as a file of comma-separated values (CSV) and its reading with pandas, and typical analyses of the table such as per-volume means, the ranking of two models and the detection of clipped inputs. [Core Concepts](Core-Concepts#data-flow) places the result object at the end of the data flow of a run.

## The Result Object

Every run ends in an `EvaluationResult`, which holds the records (`ImageEvaluatorRecord`) of all evaluated files together with the registry of the run. The object writes nothing to disk by itself. The following table lists its methods.

| Method | Effect |
|---|---|
| `to_frame()` | Returns all records as a pandas DataFrame with the fixed columns in record order followed by one column per non-builtin metric specification of the registry. No file is written. |
| `generate_report(report_path=REPORT)` | Calls `to_frame()`, creates the parent directories of the path, writes the frame as CSV without the index, prints `CSV written: <path>` and returns the frame. The default path is `constants.REPORT`, which is `report/report.csv` relative to the working directory. |
| `aggregate_volumes()` | Condenses a per-slice run of the segmentation metrics into per-volume numbers by summing the voxel counts before forming ratios, as described in [Segmentation Evaluation](Segmentation-Evaluation#aggregating-slice-results). |
| `EvaluationResult.from_records(records, registry)` | Builds a result from a flat list of records returned by one or more evaluators and the registry they used. This is the constructor of every result, as shown in [Core Concepts](Core-Concepts#data-flow) and in the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory). |

The following example evaluates the two volumes of `model_a` against the target volumes with Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM) through the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory), which this page defines in its first example, and lists the columns of the table.

```python
from pathlib import Path

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import ImageLoader, find_matching_target, list_images, load_pair
from iqaevaluator.metrics import PSNR, SSIM, MetricRegistry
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


registry = MetricRegistry(PSNR, SSIM)
model_a = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry)
df = model_a.to_frame()
print(df.shape)
print(list(df.columns))
```

```text
(24, 31)
['image_id', 'source_model', 'mode', 'scoring', 'slice_index', 'is_empty', 'normalization', 'scale_lo', 'scale_hi', 'input_min', 'input_max', 'channels', 'psnr', 'ssim', 'lpips', 'dists', 'radimagenet_lpips', 'fsim', 'gmsd', 'vsi', 'dreamsim', 'clipiqa', 'clip_iqa_lung', 'clip_iqa_brain', 'brisque', 'niqe', 'musiq', 'maniqa', 'paq2piq', 'piqe', 'ilniqe']
```

The table has one row per slice and 31 columns although only two metrics were registered. The 19 built-in metric columns are fields of the record and exist in every table, and a column of a metric that was not registered stays empty.

## Columns

The columns follow the fields of `ImageEvaluatorRecord` in declaration order. The following table lists them with their content.

| Column | Content |
|---|---|
| `image_id` | Identifier of the row, built from the file name without extensions. In slice mode the suffix `_s<NNN>` with the three-digit slice index is appended, in volume mode nothing is appended. When `source_model` is set, the identifier is prefixed with that name and a slash. |
| `source_model` | Name of the model that produced the input, as passed to the evaluator, empty when none was passed. |
| `mode` | `full_reference` when a target was available for the file, otherwise `no_reference`. |
| `scoring` | `slice` or `volume` according to the scoring mode of the run ([Scoring Modes](Scoring-Modes)). |
| `slice_index` | Position of the slice in the volume in slice mode, empty in volume mode. |
| `is_empty` | `True` when the slice had no content on either side and was not scored, always `False` in volume mode. |
| `normalization` | Name of the normalization strategy used while loading. |
| `scale_lo`, `scale_hi` | Bounds of the range mapped onto [0, 1], taken from the target in a Full-Reference (FR) evaluation, empty under strategies without a fixed range such as `Mask()` and `Raw()` ([Normalization](Normalization#logged-columns)). |
| `input_min`, `input_max` | Raw extremes of the input before normalization. |
| `channels` | Number of channels of the input after pairing, 1 for a grayscale image and 3 for a color image ([Loading Images](Loading-Images#color-images)). The value states what was available to the metrics, not what an individual metric used. |
| `psnr`, `ssim`, `lpips`, `dists`, `radimagenet_lpips`, `fsim`, `gmsd`, `vsi`, `dreamsim` | The nine built-in FR metrics, empty without a target, without registration or after a failure. |
| `clipiqa`, `clip_iqa_lung`, `clip_iqa_brain`, `brisque`, `niqe`, `musiq`, `maniqa`, `paq2piq`, `piqe`, `ilniqe` | The ten built-in No-Reference (NR) metrics, empty without registration or after a failure. |
| Columns from `extra` | One column per non-builtin metric specification of the registry, named after the metric, placed after the fixed columns. The values come from the field `extra` of the record. |

The 11 segmentation metrics of `SEGMENTATION_METRICS`, every DreamSim configuration other than the default `dreamsim` and every user-registered metric have `builtin=False` in their specification and therefore appear as extra columns. The names of the extra columns come from the registry that the result holds, not from the records. The function `run()` passes on the registry of the metrics that can serve the chosen scoring mode, so a non-builtin metric skipped for that mode has no column at all, while a skipped built-in metric keeps its empty column. The following example builds an empty result from a registry with PSNR, Dice and a DreamSim variant and shows the two extra columns at the end.

```python
from iqaevaluator.metrics import DICE, dreamsim_spec

mixed = MetricRegistry(PSNR, DICE, dreamsim_spec(dreamsim_type="dino_vitb16"))
print(list(EvaluationResult.from_records([], mixed).to_frame().columns)[-4:])
```

```text
['piqe', 'ilniqe', 'dice', 'dreamsim_dino_vitb16']
```

## The Model Identifier

The column `source_model` stays empty unless a model name is passed, in which case the rows of two models evaluated in separate runs are told apart by the run, not by the row. The argument `source_model` of `build_evaluator()`, which `run()` forwards, fills the column and prefixes every `image_id` with the name, which makes the rows of several models distinguishable in one table. The following example scores the first subject of both models with the single-pair form from [Core Concepts](Core-Concepts#data-flow), concatenates the records and groups the table by model.

```python
records = []
for name in ("model_a", "model_b"):
    inp, tgt = load_pair(Path(f"data/generated/{name}/subject01_t1.nii.gz"), Path("data/reference/subject01_t1.nii.gz"))
    records += build_evaluator(inp, tgt, registry, source_model=name).run_evaluation()
both = EvaluationResult.from_records(records, registry).to_frame()
print(both[["image_id", "source_model", "psnr"]].iloc[[1, 13]].round(3).to_string())
print(both[~both.is_empty].groupby("source_model")[["psnr", "ssim"]].mean().round(3).to_string())
```

```text
                     image_id source_model    psnr
1   model_a/subject01_t1_s001      model_a  31.299
13  model_b/subject01_t1_s001      model_b  30.100
                psnr   ssim
source_model               
model_a       28.929  0.874
model_b       27.900  0.500
```

## Writing and Reading the Report

The method `generate_report()` writes the table as CSV and returns the same frame that `to_frame()` returns. Empty values are written as empty fields, and the index is not written. The following example writes the table of `model_a` and reads it back with pandas.

```python
import pandas as pd

report = model_a.generate_report(Path("report/model_a.csv"))
back = pd.read_csv("report/model_a.csv")
print(back.shape == report.shape)
print(back[["image_id", "slice_index", "is_empty", "psnr", "ssim"]].head(3).round(3).to_string())
print(back.dtypes[["slice_index", "is_empty", "psnr", "source_model"]].to_string())
```

```text
CSV written: report/model_a.csv
True
            image_id  slice_index  is_empty    psnr   ssim
0  subject01_t1_s000            0      True     NaN    NaN
1  subject01_t1_s001            1     False  31.299  0.939
2  subject01_t1_s002            2     False  29.280  0.891
slice_index      int64
is_empty          bool
psnr           float64
source_model   float64
```

pandas reads empty fields back as `NaN`, so a column that was entirely empty, such as `source_model` here, becomes a numeric column of `NaN` and an integer column with gaps becomes a floating-point column. Without an argument, `generate_report()` writes to the default path `report/report.csv`.

## Analysis with pandas

The table is an ordinary DataFrame, and the following examples show three common questions. The first question asks for per-volume means of an image quality metric in a per-slice run. The volume identifier is the slice identifier without the suffix `_s<NNN>`, which a regular expression removes. Empty slices are excluded, because they carry no values.

```python
scored = df[~df.is_empty]
volume = scored.image_id.str.replace(r"_s\d+$", "", regex=True)
print(scored.groupby(volume)[["psnr", "ssim"]].mean().round(3).to_string())
```

```text
                psnr   ssim
image_id                   
subject01_t1  28.929  0.874
subject02_t1  28.858  0.874
```

Such a mean is a summary of the slices, not a measurement of the volume. The rows of one volume are not independent samples, because normalization scales the whole volume once and every slice tensor depends on the rest of its stack ([Normalization](Normalization#coupling-to-the-target-range)). For ratio metrics such as Dice the mean of per-slice values is wrong altogether, and `aggregate_volumes()` sums the counts first ([Segmentation Evaluation](Segmentation-Evaluation#aggregating-slice-results)). A per-volume value of PSNR or SSIM comes from a run in volume mode, which uses a different estimator ([Scoring Modes](Scoring-Modes#comparability)).

The second question ranks two models by the mean of one metric. The property `direction` of the registry states for every metric whether a higher or a lower value is better, so the sort order is derived from it instead of being hard-coded. The unpaired scan of `model_b` has no target, and its rows contribute no FR values.

```python
model_b = run(Path("data/generated/model_b"), Path("data/reference"), registry=registry)
runs = {"model_a": model_a.to_frame(), "model_b": model_b.to_frame()}
means = pd.DataFrame({name: frame[~frame.is_empty][["psnr", "ssim"]].mean() for name, frame in runs.items()}).T
ascending = registry.direction["psnr"] == "lower_is_better"
print(means.sort_values("psnr", ascending=ascending).round(3).to_string())
```

```text
           psnr   ssim
model_a  28.894  0.874
model_b  27.836  0.496
```

The third question finds rows whose input exceeded the intensity range of the target and was clipped during normalization. In an FR evaluation `scale_hi` is the upper bound of the target, and `input_max` above it indicates clipping ([Normalization](Normalization#logged-columns)). The volumes of `model_b` are brighter than their targets, so every one of their slice rows matches, while the unpaired scan is scaled on its own range and does not.

```python
df_b = model_b.to_frame()
clipped = df_b[df_b.input_max > df_b.scale_hi]
print(len(clipped), len(df_b))
print(clipped.image_id.str.replace(r"_s\d+$", "", regex=True).unique().tolist())
```

```text
24 36
['subject01_t1', 'subject02_t1']
```

[Worked Examples](Worked-Examples) combines these steps into complete scenarios, and [Extending the Framework](Extending-the-Framework) shows how a user-registered metric adds its own column to the table.
