# Testing and Calibration

This page describes how the framework is verified. It covers the structure of the test suite, the commands that run it, the calibration of the segmentation metrics against hand-derived values and independent reference implementations, and the calibration report that is generated from these cases. The test suite serves as the executable specification of the framework and exercises the public path on which reported results arise. The commands on this page run in the repository root and require the environment `calibration` described in [Installation](Installation#environments).

## Test Suite

The directory `tests/` mirrors the source modules of the package. Almost every module under `src/iqaevaluator` has a test file of the same name, such as `test_image_loader.py` for `image_loader.py` and `test_volume_evaluator.py` for `volume_evaluator.py`. The MONAI-backed segmentation metrics in `monai_metrics.py` are tested in `test_segmentation_metrics.py`, and the small modules `constants.py`, `evaluator_factory.py` and `metric_spec.py` are exercised through the tests of the modules that use them. Further files cover behavior that spans several modules, namely the voxel geometry of loaded images in `test_image_geometry.py`, the empty-mask policy for every segmentation metric in both scoring modes in `test_mask_policy.py`, the import order of the metric modules in `test_import_order.py` and the integration of DreamSim in `test_dreamsim_integration.py`. The handling of color images is tested where it is implemented, in `test_image_loader.py` for decoding, luma and pairing, in `test_iqa_evaluator.py` for the tensor each metric receives, and in `test_metrics.py` with color pairs that show that color reaches the metrics.

The file `tests/conftest.py` provides synthetic fixtures that need no network access and no data files. Images are generated from seeded random numbers and written to temporary files, among them a Portable Network Graphics (PNG) image, an input and target pair, a four-dimensional Neuroimaging Informatics Technology Initiative (NIfTI) file and a callable that satisfies the metric protocol without any backend. Two fixtures are volumes with fully anisotropic voxels, a NIfTI file with 1.0 by 1.5 by 1.2 mm and a Nearly Raw Raster Data (NRRD) file written with SimpleITK with 0.5 by 0.75 by 2.0 mm. All three voxel sizes differ on purpose, so that a transposed axis in the spacing tuple of a decoder becomes visible in a test and not only a mix-up of depth and in-plane axes. The fixtures themselves need no network. Tests of pyiqa-backed metrics such as the Learned Perceptual Image Patch Similarity (LPIPS) use the real backend and obtain its weights on the first run like any evaluation does ([Installation](Installation#model-weights)). The integration tests of DreamSim are skipped unless its weights are already cached in `models/dreamsim`, so that a test run never triggers the download of about one gigabyte, and the tests of `radimagenet_lpips` are skipped when the weights file `models/RadImageNet_pytorch/ResNet50.pt` is absent.

## Running the Tests

The Hatch script `test` of the environment `calibration` runs pytest on the directory `tests`. The suite comprises 854 tests, which the following command counts without running them.

<!-- example: norun -->
```bash
hatch run calibration:test --collect-only -q
```

```text
...
854 tests collected in 5.45s
```

The whole suite is run with the same script without arguments.

<!-- example: norun -->
```bash
hatch run calibration:test
```

Arguments after the script name are passed to pytest, so a single test file or a pytest expression restricts the run. The following command runs the tests of the normalization strategies only.

<!-- example: norun -->
```bash
hatch run calibration:test -q tests/test_normalization.py
```

```text
........................................................                 [100%]
56 passed in 0.87s
```

Without Hatch, the interpreter of the environment runs pytest directly, as in `.venv-calibration/bin/python -m pytest tests/test_normalization.py`. The tools pytest, ruff, pre-commit and yapf are declared only for the environment `calibration`, so the test suite runs there and not in the runtime environment `.venv`.

## Calibration

A test can only show that a metric returns what the test expects. Calibration shows that the expected value is right. The directory `tests/calibration/` therefore holds cases whose values are derived by hand and compares the framework against them, against the implementations the community cites and against the test cases of MONAI itself. The following table lists the modules of the calibration package and their role.

| Module | Role |
|---|---|
| `cases.py` | Defines `CalibrationCase` with the fixture, the hand value, its derivation and the source of the definition. Cases are of the kind `hand` (a value derived in a few lines), `policy` (the empty-mask policy, expected values 0 or undefined) or `random` (seeded random blobs at three spacings, compared against MedPy without a hand value). |
| `harness.py` | Runs a case through the public path. The fixture is written as a NIfTI file with its spacing, loaded with `load_pair()` under the normalization strategy of the case, registered in a `MetricRegistry` and scored by the evaluator that `build_evaluator()` selects, so the calibration also covers the loader and the registry, not only the adapter. |
| `official.py` | Binds MedPy 0.5.2, surface-distance 0.1 and panopticapi at commit `7bb4655`, and vendors the function `mask_to_boundary` of the boundary-iou-api. It separates implementations of the same definitional variant, which are used in equality assertions, from divergent variants, which are reported for orientation only. |
| `monai_cases.py` | Copies fixtures and expected values from the test files of MONAI 1.6.0 and runs them through `Mask()` or `Raw()` and the adapters, which proves that `percentile`, `symmetric`, `class_thresholds`, `match_iou_threshold`, `metric_name` and `spacing` reach MONAI unchanged. |
| `report.py` | Renders the calibration report `docs/calibration/segmentation.md` in the working copy from the current cases. |

Five test files cover the comparison layers. The file `test_hand.py` asserts that the framework reproduces every hand value and applies the empty-mask policy. The file `test_official.py` asserts equality with the official implementation of the same variant, `test_official_hand.py` asserts that the official implementation itself reproduces the hand value, which pins the reference, `test_monai_cases.py` asserts the expected values of MONAI and `test_random.py` compares the seeded random blobs against MedPy. A sixth file, `test_report.py`, renders the report on a small subset and checks that it holds no blank cells. The reference packages are installed by the extra `calibration` of `pyproject.toml`. When a package is missing, the tests that need it are skipped with a named reason such as `reference package missing`, and the tests that need no extra continue to run. A case without an official implementation of the framework's variant is skipped with the reason `no official implementation` and remains covered by its hand value.

Two divergent variants are deliberately not treated as equal. MedPy computes `hd95` as the 95th percentile over the concatenated directed distances, while MONAI and the framework take the maximum of the two directed percentiles, so MedPy serves as a same-variant reference only for the plain Hausdorff distance at `percentile=None`. The package surface-distance weights every surface element by its area, while MONAI and the framework count one surface voxel as one element, so its values for the Average Symmetric Surface Distance (ASSD), the Normalized Surface Dice (NSD) and the Hausdorff Distance 95 (HD95) appear in the report but never in an assertion. The three-dimensional physical boundary band of `boundary_iou` is an extension of the framework and has a hand value only, while its two-dimensional case is checked against the vendored reference.

## Calibrated Metrics

The following table lists, per section of the calibration report, the number of hand cases, the official reference of the same variant and the number of test cases of MONAI 1.6.0. Every metric additionally has three policy cases with an empty prediction, an empty reference and two empty masks, and `dice`, `hausdorff95` and `assd` have three seeded random cases each at the spacings (1.0, 1.0, 1.0), (1.0, 1.0, 3.0) and (2.5, 0.8, 0.8) mm.

| Metric | Hand cases | Official reference | MONAI cases |
|---|---|---|---|
| `dice` | 5 (block shift, anisotropic block shift, outlier voxel, label map with `Mask(label=2)` and with `Mask()`) | MedPy `dc` | 3 |
| `hausdorff95` | 5 (block shift and outlier voxel, each as HD95 and as plain Hausdorff distance, anisotropic block shift) | MedPy `hd` for `percentile=None`, none for the 95th percentile | 10 |
| `assd` | 4 (block shift, anisotropic block shift, outlier voxel, directed distance with `symmetric=False`) | MedPy `assd` and `asd` | 5 |
| `nsd` | 3 (block shift, anisotropic block shift, outlier voxel) | None, the author implementation is area-weighted | 2 |
| `panoptic_quality` | 1 (two instances against one matched, one missed and one spurious instance) | panopticapi `pq_compute_single_core` | 3 |
| `boundary_iou` | 3 (through-plane shift, in-plane shift, two-dimensional square) | boundary-iou-api `mask_to_boundary` for the two-dimensional case | 0 |
| `vs` | 0, policy cases only | None, counts-based | 0 |

The counts `v_pred`, `v_gt` and `tp` and the signed variant `vs_signed` have no section of their own. They are integer counts of the same masks and are checked in the unit tests and through the policy cases, and `vs` is a ratio of these counts. The anisotropic cases share the fixture of the block shift at a spacing of (1, 1, 3) mm, so the same one-voxel displacement measures 3 mm and shows whether the spacing reaches the metric in the right axis order.

## Reading the Calibration Report

The report `docs/calibration/segmentation.md` is not part of the repository. It is written into the working copy by the Hatch script `report` described below, so it always reflects the code and the installed reference packages of the machine that generated it. The header of the report names the generation date, the framework commit and the versions of the framework stack and of the reference packages.

The report applies one order of authority. The first authority is the definition of the metric applied by hand to a fixture small enough for the derivation to fit in a few lines, because a reviewer can check the arithmetic. The second authority is the implementation the community cites, run on the same fixture with the same definitional variant. The third authority is the test cases of MONAI, run through the loader and the adapters of the framework. Each metric section holds one table per authority. The table of hand cases has the columns `case`, `hand value`, `derivation`, `official (package@version, variant)`, `framework`, `Δ` and `divergent variants`. The column `Δ` is the framework value minus the hand value. In the committed report its magnitude stays below 2e-7 for every case, which is the floating-point noise of a `float32` computation. The column `official` names the package, the function and the variant, or states that no same-variant implementation exists. The column `divergent variants` shows the values of the other variants, such as the MedPy `hd95` or the area-weighted surface-distance values, for orientation. A value there that differs from the framework value is expected and documents a difference in definition, not an error. The tables of the empty-mask policy and of the MONAI cases show the expected value next to the framework value, where an em dash stands for an undefined value that the framework records as empty. Cases in which MONAI answers infinity, `NaN` or a Dice value of 1 for two empty masks are asserted according to the policy of the framework instead, and their source column says so ([Segmentation Evaluation](Segmentation-Evaluation#empty-masks)).

## Regenerating the Report

The Hatch script `report` of the environment `calibration` runs `tests/calibration/report.py`, which evaluates every case and every MONAI case through the harness and overwrites `docs/calibration/segmentation.md`. The script needs the extra `calibration` for the official columns, and a missing package appears in the report as `n/a` with the package name, never as a silent blank.

<!-- example: norun -->
```bash
hatch run calibration:report
```

The report is regenerated after any change to the segmentation adapters, to the loader or to the cases, so that the report describes the current code. [Extending the Framework](Extending-the-Framework) describes how a new metric is added, and a new segmentation metric belongs in `cases.py` with a hand-derived case before it is registered.
