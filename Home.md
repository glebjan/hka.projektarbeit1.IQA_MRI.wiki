# iqaevaluator

The framework `iqaevaluator` evaluates synthetically generated or reconstructed images and volumes, either against an available reference image (the target) or without one. It is not tied to a single domain. Medical volumes from computed tomography (CT) and magnetic resonance imaging (MRI) are the starting point of its development, and ordinary two-dimensional images take the same path through loading, evaluation and result. Instead of a collection of individual scripts, the framework provides one reusable tool that returns a table of scores per slice or per volume.

## Metric Families

The metrics are organized in four families. Full-Reference (FR) metrics compare the input with a target, No-Reference (NR) metrics assess the input on its own, and segmentation metrics compare a predicted mask with a reference mask to measure the usefulness of an image for a downstream task. The following table lists the four families with their requirement for a target and the registered metric names.

| Family | Needs target | Examples | Question answered |
|---|---|---|---|
| Signal-based FR | Yes | `psnr`, `ssim`, `fsim`, `gmsd`, `vsi` | How closely do the intensities and local structures of the input follow the target? |
| Learning-based FR | Yes | `lpips`, `dists`, `radimagenet_lpips`, `dreamsim` | How similar do input and target appear in the feature space of a trained network? |
| NR | No | `clipiqa`, `clip_iqa_lung`, `clip_iqa_brain`, `brisque`, `niqe`, `ilniqe`, `piqe`, `musiq`, `maniqa`, `paq2piq` | How plausible and free of distortions does the input appear without any comparison image? |
| Segmentation | Yes | `dice`, `hausdorff95`, `nsd`, `assd`, `panoptic_quality`, `boundary_iou`, `vs`, `vs_signed`, `v_pred`, `v_gt`, `tp` | How well does a predicted mask agree with the reference mask in overlap, boundary and volume? |

The image quality metrics comprise 18 metrics in `BUILTIN_METRICS` and DreamSim, which is registered separately because it downloads about one gigabyte of weights. The 11 segmentation metrics are collected in `SEGMENTATION_METRICS`. The [Metric Catalog](Metric-Catalog) describes every metric in detail.

## Scope

The framework deliberately omits several tasks. It offers no graphical user interface, performs no statistical analysis of the result table and does not train metric models. It also does not resample an input and a target that lie on different grids, so the two images of a pair must share one grid before evaluation.

## Properties

Every run uses a registry that starts empty and contains only the metrics registered explicitly for that run, so the computational cost and any weight download remain visible in the call. Every result row records the normalization strategy and the intensity range used for scaling, which keeps scores traceable. Color images in the Portable Network Graphics (PNG) and Joint Photographic Experts Group (JPEG) formats keep their three channels, each metric receives the number of channels its specification requires, and every row records how many channels the input held ([Loading Images](Loading-Images#color-images)). A failing metric does not abort the evaluation, and its values stay empty. A file that the package refuses, for example because input and target differ in shape, raises a `ValueError` that names the cause, so a run over many files can report it and continue with the next file. A file that its decoder cannot read raises the error of the decoding library instead. The evaluation core knows metric libraries only through a narrow protocol, and each backend is connected through an exchangeable adapter, so libraries can be replaced without changes to the core. The evaluation itself writes no files, which allows results to be inspected in memory and checked against known values.

## Page Guide

The following table lists the pages of this wiki with their purpose.

| Page | Purpose |
|---|---|
| [Installation](Installation) | Requirements, the two environments, model weights, device selection and working directory |
| [Quick Start](Quick-Start) | A first run for a single pair and for a directory |
| [Core Concepts](Core-Concepts) | Input and target, FR and NR, registry, metric specification, record and data flow |
| [Loading Images](Loading-Images) | Supported file formats, pairing by file name, spacing and the image loader |
| [Normalization](Normalization) | Normalization strategies, coupling to the target range and the logged columns |
| [Selecting Metrics](Selecting-Metrics) | Filling a registry, metric subsets, configurable builders and skip messages |
| [Metric Catalog](Metric-Catalog) | Properties, interpretation and sources of all registrable metrics |
| [Scoring Modes](Scoring-Modes) | Slice mode versus volume mode, units, comparability and aggregation |
| [Segmentation Evaluation](Segmentation-Evaluation) | Masks, label maps, instance maps, empty masks and aggregation per volume |
| [Results and Reports](Results-and-Reports) | Result table, report columns, output as comma-separated values (CSV) and analysis with pandas |
| [Extending the Framework](Extending-the-Framework) | Custom metrics, metric specifications, backend adapters and normalization strategies |
| [Worked Examples](Worked-Examples) | Complete evaluation scenarios from data to interpretation |
| [Testing and Calibration](Testing-and-Calibration) | Test suite, calibration report and reference implementations |
| [Troubleshooting](Troubleshooting) | Framework messages with their cause and remedy |

## Background

The theoretical background and the design rationale are described in the project report *Framework für die Bildqualitätsbewertung anhand referenzbasierter und referenzloser Metriken* by Gleb Janickij (Hochschule Karlsruhe, summer semester 2026).
