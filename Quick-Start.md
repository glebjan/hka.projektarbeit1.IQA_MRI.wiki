# Quick Start

This page shows a first evaluation, once through the command-line interface (CLI) and once from Python. All commands run in the repository root with the environment `.venv` activated and `src` on `PYTHONPATH`, as described in [Installation](Installation#working-directory). The examples use files under `data/`. This directory is not part of the repository, and its paths stand for the user's own reference images and generated images or volumes.

## Command Line

The reference script `src/main.py` takes an input path and an optional target path, each either a single file or a directory. For directories, every input file is paired with the target file whose name matches it. The following call evaluates two generated slices in the Portable Network Graphics (PNG) format against their reference slices.

```bash
python src/main.py data/png/generated data/png/reference
```

```text
[case01.png] tensor size: (1, 1, 128, 128)
...
[data/png/generated/case01.png] metric 'niqe' batch failed: iteration over a 0-d tensor
...
[case02.png] tensor size: (1, 1, 128, 128)
...
CSV written: report/IXI661_report.csv
...
Report written: report/IXI661_report.csv
```

The script registers all 18 metrics of `BUILTIN_METRICS`, writes the result table to the path `constants.REPORT` (`report/IXI661_report.csv`) and prints the summary statistics that `describe()` computes from the table, which the output above omits. The output also contains messages of the backends about loading pretrained models. The line reporting a failed `niqe` batch belongs to the expected output. The framework scores the non-empty slices of an image in batches of up to 32 slices. For a batch that holds exactly one slice, as for every two-dimensional image, the Natural Image Quality Evaluator (NIQE) backend returns a single number instead of a sequence of scores. The framework reports the failure, leaves the `niqe` value of that image empty and continues with the remaining metrics. The volumes in the Python example below are scored in batches of several slices and are not affected.

The option `--mode {slice,volume}` selects between one row per slice (the default) and one row per volume, and the option `--normalization {minmax,percentile,raw,mask}` selects the normalization strategy (default `minmax`). [Scoring Modes](Scoring-Modes) and [Normalization](Normalization) explain both choices. Hatch provides the same script as `evaluate` in the environment `default`, so the following call is equivalent to the direct invocation.

<!-- example: norun -->
```bash
hatch run evaluate data/png/generated data/png/reference
```

## Python

Computing all 18 metrics on every slice of a volume is slow on a central processing unit (CPU), so the Python example registers only three metrics. These are Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM) as Full-Reference (FR) metrics and NIQE as a No-Reference (NR) metric. The function `evaluate()` pairs the two generated volumes in `data/generated/model_a`, the input, with the target volumes in `data/reference` by file name and scores every slice.

```python
from pathlib import Path
from main import evaluate, MetricRegistry, PSNR, SSIM, NIQE

registry = MetricRegistry(PSNR, SSIM, NIQE)
result = evaluate(Path("data/generated/model_a"), Path("data/reference"), registry=registry)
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

Each row describes one slice, identified by the file name and the slice index. The column `mode` states that a target was available. Slice 0 is empty in both input and target, so it is marked with `is_empty` and receives no scores.

Without a target, the same registry yields an NR evaluation. The FR metrics PSNR and SSIM cannot be computed and stay empty, while NIQE is computed as before.

```python
nr_result = evaluate(Path("data/generated/model_b/unpaired_scan.nii.gz"), registry=registry)
nr_df = nr_result.to_frame()
print(nr_df[["image_id", "mode", "is_empty", "psnr", "ssim", "niqe"]].head(4).round(3).to_string())
```

```text
             image_id          mode  is_empty  psnr  ssim    niqe
0  unpaired_scan_s000  no_reference      True  None  None     NaN
1  unpaired_scan_s001  no_reference     False  None  None  25.344
2  unpaired_scan_s002  no_reference     False  None  None  20.937
3  unpaired_scan_s003  no_reference     False  None  None  18.242
```

The function `evaluate()` itself writes no files. The method `generate_report()` writes the result table as a file of comma-separated values (CSV) and returns it as a pandas DataFrame.

```python
report = result.generate_report(Path("report/quickstart.csv"))
```

```text
CSV written: report/quickstart.csv
```

## Next Steps

[Core Concepts](Core-Concepts) explains input and target, the registry and the data flow behind these calls. [Selecting Metrics](Selecting-Metrics) shows how a registry is filled for a specific evaluation, and [Results and Reports](Results-and-Reports) describes all columns of the result table and its further analysis.
