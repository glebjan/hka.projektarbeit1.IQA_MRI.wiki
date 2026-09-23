# Quick Start

This page shows a first evaluation from Python, once for a single pair of files and once for a whole directory. All commands run in the repository root with the environment `.venv` activated, as described in [Installation](Installation#working-directory). The examples use files under `data/`. This directory is not part of the repository, and its paths stand for the user's own reference images and generated images or volumes.

## Evaluating a Single Pair

Computing all 18 metrics of `BUILTIN_METRICS` on every slice of a volume is slow on a central processing unit (CPU), so the examples register only a few metrics. The following example scores one generated volume against its reference volume with Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM), two Full-Reference (FR) metrics. The function `load_pair()` loads both files and scales the input on the intensity range of the target, `build_evaluator()` returns the evaluator for the chosen scoring mode, and `EvaluationResult.from_records()` collects the rows of the evaluator into one result.

```python
from pathlib import Path

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import load_pair
from iqaevaluator.metrics import PSNR, SSIM, MetricRegistry

registry = MetricRegistry(PSNR, SSIM)
image, target = load_pair(Path("data/generated/model_a/subject01_t1.nii.gz"),
                          Path("data/reference/subject01_t1.nii.gz"))
records = build_evaluator(image, target, registry, mode="slice").run_evaluation()
result = EvaluationResult.from_records(records, registry)
print(result.to_frame()[["image_id", "mode", "is_empty", "psnr", "ssim"]].head(4).round(3).to_string())
```

```text
            image_id            mode  is_empty    psnr   ssim
0  subject01_t1_s000  full_reference      True     NaN    NaN
1  subject01_t1_s001  full_reference     False  31.299  0.939
2  subject01_t1_s002  full_reference     False  29.280  0.891
3  subject01_t1_s003  full_reference     False  28.403  0.862
```

Each row describes one slice, identified by the file name and the slice index. The column `mode` states that a target was available. Slice 0 is empty in both input and target, so it is marked with `is_empty` and receives no scores.

## Evaluating a Directory

The package provides the building blocks of a run over many files but no function that walks a directory, because the handling of unmatched files and failures belongs to the study. The following function `run()` is the form used throughout this wiki. It pairs every supported file under the directory `inputs` with the file under `targets` whose name shares the longest prefix of at least four characters, loads a file without such a match on its own, and collects all rows into one result.

```python
from pathlib import Path

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import ImageLoader, find_matching_target, list_images, load_pair
from iqaevaluator.metrics import MetricRegistry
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
```

The function `list_images()` searches a directory recursively and returns its supported files in sorted order. A single file is therefore evaluated in the form of the previous section, because a file passed as `inputs` yields no images. A single file or a missing path passed as `targets` yields no candidates, so every input is then evaluated without a target and no message points to the cause. The method `registry.select(mode)` is a pure query that splits the registered metrics into those that can serve the scoring mode and those that cannot, and `run()` prints one line per skipped metric with its reason. Every refusal of the package raises a `ValueError`, for example for input and target of different shape, for different voxel sizes in volume mode, for an image without spatial depth in volume mode and for an ambiguous color mask. The function `run()` reports such a file and continues with the next one. A file that its decoder cannot read, such as a truncated PNG or NIfTI file, raises the error of the decoding library, which is not a `ValueError` and stops `run()`. A metric that fails during the computation does not raise. The evaluator prints the failure, leaves the value of that metric empty and continues with the remaining metrics.

The following call evaluates the two generated volumes in `data/generated/model_a` against the target volumes in `data/reference` with PSNR, SSIM and the Natural Image Quality Evaluator (NIQE), a No-Reference (NR) metric.

```python
from iqaevaluator.metrics import NIQE, PSNR, SSIM

registry = MetricRegistry(PSNR, SSIM, NIQE)
result = run(Path("data/generated/model_a"), Path("data/reference"), registry=registry)
df = result.to_frame()
print(df[["image_id", "mode", "is_empty", "psnr", "ssim", "niqe"]].head(4).round(3).to_string())
```

```text
            image_id            mode  is_empty    psnr   ssim    niqe
0  subject01_t1_s000  full_reference      True     NaN    NaN     NaN
1  subject01_t1_s001  full_reference     False  31.299  0.939  25.459
2  subject01_t1_s002  full_reference     False  29.280  0.891  21.765
3  subject01_t1_s003  full_reference     False  28.403  0.862  17.553
```

Without a target, every input is loaded on its own and the evaluation is NR. The FR metrics PSNR and SSIM cannot be computed and stay empty, while NIQE is computed as before. The following call scores two generated slices in the Portable Network Graphics (PNG) format, each a single two-dimensional image.

```python
nr_result = run(Path("data/png/generated"), registry=registry)
print(nr_result.to_frame()[["image_id", "mode", "is_empty", "psnr", "ssim", "niqe"]].round(3).to_string())
```

```text
      image_id          mode  is_empty  psnr  ssim    niqe
0  case01_s000  no_reference     False  None  None  16.526
1  case02_s000  no_reference     False  None  None  16.889
```

The evaluation itself writes no files. The method `generate_report()` writes the result table as a file of comma-separated values (CSV) to the path `constants.REPORT` (`report/report.csv`) or to a path passed as argument, and returns the table as a pandas DataFrame.

```python
report = result.generate_report()
```

```text
CSV written: report/report.csv
```

## Next Steps

[Core Concepts](Core-Concepts) explains input and target, the registry and the data flow behind these calls. [Selecting Metrics](Selecting-Metrics) shows how a registry is filled for a specific evaluation, and [Results and Reports](Results-and-Reports) describes all columns of the result table and its further analysis.
