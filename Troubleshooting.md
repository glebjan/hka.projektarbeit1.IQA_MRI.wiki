# Troubleshooting

This page lists the messages that the framework prints or raises, each with its cause and its remedy. The messages are grouped by the stage of a run in which they occur, from finding and pairing files, through the scoring mode and the masks, to the configuration of metrics and the environment. Every message shown here was copied from a run of the example above it or from the page that is referenced in its section. The examples use the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory), which the first example defines. A refusal that concerns one file is raised by the package as a `ValueError`, and `run()` prints it with the prefix `[<name>] not evaluated` and continues with the next file. Messages prefixed with `[<path>] metric '<name>' batch failed` or `metric '<name>' failed` concern one metric on one batch or volume, whose values stay empty while the run continues ([Core Concepts](Core-Concepts#fault-tolerance)). Messages that begin with `[WARNING]` change nothing in the result table and point to a decision worth checking.

## Files and Pairing

### Input and target differ in shape

The following example evaluates a pair whose input has 10 slices and whose target has 12.

```python
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from iqaevaluator.evaluation_result import EvaluationResult
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.image_loader import ImageLoader, find_matching_target, list_images, load_pair
from iqaevaluator.metrics import DICE, HAUSDORFF95, LPIPS, NIQE, PSNR, SSIM, MetricRegistry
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


broken = run(Path("data/broken/shape/generated"), Path("data/broken/shape/reference"), registry=MetricRegistry(PSNR))
print(len(broken.to_frame()))
```

```text
[subject01_t1.nii.gz] not evaluated: shape mismatch: input (10, 1, 128, 128) vs target (12, 1, 128, 128) — differing: depth (10 vs 12).
0
```

The evaluator compares the tensor shapes `(D, C, H, W)` of input and target and rejects the pair when they differ along any axis. The message names each differing axis as `depth`, `channels`, `height` or `width` with both sizes. The framework does not resample or crop, so both files of a pair must be produced on the same grid. When only the channels differ, the message adds a hint to `load_pair()`, which puts a pair of one color and one grayscale image on one channel, as described in [A color image and a grayscale image form one pair](#a-color-image-and-a-grayscale-image-form-one-pair). For a directory, [Loading Images](Loading-Images#surveying-a-dataset) shows how `analyze()` lists the shapes of every file in advance.

### Input and target are recorded at different voxel sizes

Volume mode compares the voxel spacing of input and target for exact equality. The following example scores a Neuroimaging Informatics Technology Initiative (NIfTI) input against the same volume stored as a Nearly Raw Raster Data (NRRD) file.

```python
nifti, nrrd = load_pair(Path("data/generated/model_a/subject01_t1.nii.gz"), Path("data/other/subject01_t1.nrrd"))
try:
    build_evaluator(nifti, nrrd, MetricRegistry(PSNR), mode="volume")
except ValueError as exc:
    print(exc)
```

```text
'subject01_t1.nii.gz' and 'subject01_t1.nrrd' are recorded at different voxel sizes ((3.0, 0.8999999761581421, 0.8999999761581421) vs (3.0, 0.9, 0.9), in millimetres as depth/height/width). Comparing them directly would measure that size difference rather than image quality. Resample one onto the other's grid first — and note that which one you resample changes the scores.
```

Two causes lead to this message. When the two spacings in the message differ substantially, as in the 2.5 mm against 3.0 mm pair shown in [Scoring Modes](Scoring-Modes#volume-mode), the files lie on different grids, and one of them has to be resampled outside the framework before the evaluation. When the two spacings differ only in the last decimal places, as above, the files describe the same grid in different formats. NIfTI headers store voxel sizes in single precision, so a spacing of 0.9 mm reads as 0.8999999761581421, while the SimpleITK formats NRRD, MetaImage and Digital Imaging and Communications in Medicine (DICOM) files return 0.9 exactly. The comparison is exact and treats this as a mismatch. The remedy is to store input and target of one evaluation in the same format, as described in [Loading Images](Loading-Images#the-image-loader). Slice mode does not compare spacings and scores such a pair without complaint.

### A target matches several inputs or no input

Inputs are paired with the target whose file name shares the longest common prefix of at least four characters ([Loading Images](Loading-Images#pairing-inputs-with-targets)). The pairing prints no message when two inputs share one target or when a target is never used. The following example checks a directory in which two variants of one subject meet one target, while a second target stays unused.

```python
targets = list_images(Path("data/reference"))
matches = [find_matching_target(path, targets) for path in list_images(Path("data/pitfalls/generated"))]
print([match.name for match in matches])
print([target.name for target in targets if target not in matches])
```

```text
['subject01_t1.nii.gz', 'subject01_t1.nii.gz']
['subject02_t1.nii.gz']
```

The name `subject01_t1_v2` shares more characters with `subject01_t1` than with `subject02_t1`, so both inputs are scored against the first target. The remedy is to give every generated file exactly the base name of its target and to keep variants of one model in separate directories. A check of this kind before a run reveals pairings that were not intended.

### A directory holds no supported image file

The following example creates a directory that contains only a text file and evaluates it.

```python
notes = Path("report/notes")
notes.mkdir(parents=True, exist_ok=True)
(notes / "readme.txt").write_text("no images here\n")
print(list_images(notes), len(run(notes, registry=MetricRegistry(PSNR)).to_frame()))
```

```text
[] 0
```

A directory is walked recursively, and only files with the extensions `.png`, `.jpg`, `.jpeg`, `.dcm`, `.nii`, `.nii.gz`, `.nrrd`, `.mha` and `.mhd` are kept. Files with any other extension are ignored without a message, so a directory of images with an unlisted extension yields an empty result. The same holds for a path that does not exist and for a single file passed to `run()`, because `list_images()` returns an empty list for both. Passed as `targets`, such a path leaves every input without a candidate, so the run evaluates every input without a target, prints no message and leaves the Full-Reference (FR) columns empty. A column `mode` that holds only `no_reference` points to this cause. The remedy is to convert the images into one of the supported formats, to check the path, or to evaluate a single file with the form shown in [Quick Start](Quick-Start#evaluating-a-single-pair).

### Unsupported format

A single file with an unsupported extension is rejected when the loader is created. The following example loads the text file of the previous section directly.

```python
try:
    ImageLoader(notes / "readme.txt")
except ValueError as exc:
    print(exc)
```

```text
Unsupported format: report/notes/readme.txt
```

The extension decides the decoder, compared case-insensitively, and there is no detection by content. A file whose extension does not match its content, such as a NIfTI file saved without the `.nii` suffix, is rejected in the same way. The remedy is to rename or convert the file. [Loading Images](Loading-Images#supported-formats) lists the decoders and the steps each one applies.

### A color image and a grayscale image form one pair

The following example pairs a generated color image with a grayscale reference image.

```python
mixed = run(Path("data/png/mixed/generated"), Path("data/png/mixed/reference"), registry=MetricRegistry(PSNR))
print(mixed.to_frame()[["image_id", "channels", "psnr"]].round(3).to_string())
```

```text
[house01.png vs house01.png] one image is colour and the other greyscale — both are compared on luma (one channel).
       image_id  channels    psnr
0  house01_s000         1  39.482
```

The message is informational. The function `load_pair()` compares both images on luma with one channel whenever exactly one side is a color image, so the column `channels` holds 1. The usual cause is a difference in file format, such as a grayscale picture exported as red-green-blue (RGB). When a color comparison is intended, both files have to be color images ([Loading Images](Loading-Images#color-images)).

### A file holds more than one component per pixel

The following example writes an NRRD file whose voxels hold three components and loads it.

```python
vector = sitk.GetImageFromArray(np.zeros((4, 16, 16, 3), np.float32), isVector=True)
sitk.WriteImage(vector, "report/vector.nrrd")
try:
    ImageLoader(Path("report/vector.nrrd")).raw
except ValueError as exc:
    print(exc)
```

```text
[vector.nrrd] this file holds 3 components per pixel. Colour/vector images are supported for PNG and JPEG only; extract the component you want to score.
```

Color is supported for Portable Network Graphics (PNG) and Joint Photographic Experts Group (JPEG) files only. A medical format with several components per pixel, such as a vector field or an RGB volume, has no single intensity to score, so the loader refuses it instead of guessing. The remedy is to extract the component to be scored and to store it as a single-component file.

## Scoring Modes

### File refused in volume mode because it is not a 3D volume

The following example requests volume mode for the pairs of PNG images.

```python
png = run(Path("data/png/generated"), Path("data/png/reference"), registry=MetricRegistry(PSNR), mode="volume")
print(len(png.to_frame()))
```

```text
[case01.png] not evaluated: 'case01.png' is not a 3D volume, so it cannot be scored in volume mode. Its slices are not stacked along a spatial axis — this is the case for PNG and JPEG images, for a single slice, and for 4D scans whose frames are time steps. Score it with mode='slice' instead.
[case02.png] not evaluated: 'case02.png' is not a 3D volume, so it cannot be scored in volume mode. Its slices are not stacked along a spatial axis — this is the case for PNG and JPEG images, for a single slice, and for 4D scans whose frames are time steps. Score it with mode='slice' instead.
0
```

Volume mode requires a real spatial depth axis with more than one slice, which the loader reports as `is_volumetric`. PNG and JPEG images, single-slice files of any format and four-dimensional NIfTI files, whose frames are time steps, fail this requirement, and `VolumeEvaluator` refuses them without a row. The remedy is to score these files in slice mode, which is the only mode for two-dimensional data. [Scoring Modes](Scoring-Modes#volume-mode) shows the same message for a four-dimensional file.

### No registered metric can serve the chosen mode

The following example registers only the Learned Perceptual Image Patch Similarity (LPIPS) and requests volume mode.

```python
nothing_to_score = run(Path("data/generated/model_a"), Path("data/reference"), registry=MetricRegistry(LPIPS), mode="volume")
print(nothing_to_score.to_frame()[["image_id", "scoring", "lpips"]].to_string())
```

```text
skipped lpips: this metric compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body
       image_id scoring lpips
0  subject01_t1  volume  None
1  subject02_t1  volume  None
```

Only `psnr`, `ssim` and the 11 segmentation metrics support volume mode. The method `select(mode)` of the registry returns no applicable metric here, and the evaluators accept an empty registry and return rows without metric values. The time of such a run is spent on loading only. The remedy is slice mode for LPIPS, or a check of the list of applicable metrics before the first file is loaded ([Selecting Metrics](Selecting-Metrics#filtering-by-scoring-mode)).

### Some metrics are skipped in the chosen mode

The following example registers Peak Signal-to-Noise Ratio (PSNR) and the Natural Image Quality Evaluator (NIQE) and requests volume mode without a target.

```python
skipped = run(Path("data/generated/model_a"), registry=MetricRegistry(PSNR, NIQE), mode="volume")
print(skipped.to_frame()[["image_id", "psnr", "niqe"]].to_string())
```

```text
skipped niqe: this metric compares images with a neural network trained on flat 2D pictures, so it has no way to see a stack of slices as one 3D body
       image_id  psnr  niqe
0  subject01_t1  None  None
1  subject02_t1  None  None
```

The function `run()` prints one line per excluded metric with its reason, once per run. The columns of skipped built-in metrics stay empty for every row, and a skipped metric without a built-in field, such as a DreamSim variant or a user-registered metric, has no column at all ([Results and Reports](Results-and-Reports#columns)). The reason text is shared by all 16 image quality metrics without volume support and by DreamSim, including the signal-based and statistical metrics that use no neural network, for which it stands for an implementation limited to two-dimensional images. In the example, `psnr` stays empty as well, because it is an FR metric and no target was given. The remedy is a second run in slice mode for the skipped metrics, whose values are not on the same scale as volume-mode values ([Scoring Modes](Scoring-Modes#comparability)).

### `ssim` fails on a volume with fewer than three slices

In volume mode the Structural Similarity Index Measure (SSIM) uses a three-dimensional window of MONAI that is shrunk to the largest odd size that fits every axis, but never below 3. The following example writes a pair of volumes with two slices and scores it in volume mode.

```python
thin = Path("report/thin")
(thin / "generated").mkdir(parents=True, exist_ok=True)
(thin / "reference").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2)
reference = rng.integers(0, 1000, (32, 32, 2)).astype(np.int16)
affine = np.diag([1.0, 1.0, 3.0, 1.0])
nib.save(nib.Nifti1Image(reference, affine), str(thin / "reference" / "case.nii.gz"))
nib.save(nib.Nifti1Image(reference + rng.integers(0, 50, reference.shape).astype(np.int16), affine), str(thin / "generated" / "case.nii.gz"))
two_slices = run(thin / "generated", thin / "reference", registry=MetricRegistry(PSNR, SSIM), mode="volume")
print(two_slices.to_frame()[["image_id", "psnr", "ssim"]].round(3).to_string())
```

```text
[report/thin/generated/case.nii.gz] metric 'ssim' failed: Calculated padded input size per channel: (2 x 32 x 32). Kernel size: (3 x 3 x 3). Kernel size can't be greater than actual input size
  image_id    psnr  ssim
0     case  31.104  None
```

A window of three voxels does not fit into two slices, MONAI rejects the call and the value stays empty, while `psnr` is unaffected. Such a stack is scored in slice mode instead ([Scoring Modes](Scoring-Modes#metric-support)).

## Masks

### A metric expects a binary mask

The following example loads a probability map with the default normalization strategy and scores it with the Dice Similarity Coefficient (DSC).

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

Every binary segmentation metric checks that its tensors hold exactly the values 0 and 1. `MinMax()` and `Percentile()` scale a mask like a graded image, and `Raw()` keeps the stored values, which fails the check for a label map with several classes or for a mask stored as 0 and 255. The remedy is `normalization=Mask()`, which binarizes at load time, or `Mask(label=k)` for one class of a label map ([Segmentation Evaluation](Segmentation-Evaluation#loading-masks)). Each binary metric of the registry prints its own message of this form.

### A mask is a color image

The following example evaluates a predicted mask that was saved as a colored rendering, with the brain in red and the lesion in yellow.

```python
colored = run(Path("data/masks/png_rgb/predicted"), Path("data/masks/png_rgb/reference"), registry=MetricRegistry(DICE), normalization=Mask())
print(len(colored.to_frame()))
```

```text
[case01_mask.png] not evaluated: [case01_mask.png] this is a colour image, and a mask or instance map must be unambiguous. Supply it as a single-channel file (a 0/1 or 0/255 mask, or an integer label map) instead of a coloured rendering.
0
```

Under `Mask()` and `Raw()` a color file is accepted only when its three channels are identical, and it is then reduced to one channel. A file whose channels differ cannot be turned into a mask without inventing labels, so the loader refuses it. The remedy is a single-channel file, either a 0/1 or 0/255 mask or an integer label map ([Segmentation Evaluation](Segmentation-Evaluation#color-masks)).

### A probability map holds values outside [0, 1]

The following example writes a float volume with values that resemble raw network outputs, together with a reference mask, and loads it with `Mask()`.

```python
logits = Path("report/logits")
(logits / "predicted").mkdir(parents=True, exist_ok=True)
(logits / "reference").mkdir(parents=True, exist_ok=True)
scores = np.random.default_rng(0).normal(0.0, 2.0, (16, 16, 4)).astype(np.float32)
nib.save(nib.Nifti1Image(scores, np.eye(4)), str(logits / "predicted" / "case.nii.gz"))
nib.save(nib.Nifti1Image((scores > 0).astype(np.uint8), np.eye(4)), str(logits / "reference" / "case.nii.gz"))
out_of_range = run(logits / "predicted", logits / "reference", registry=MetricRegistry(DICE), normalization=Mask())
print(len(out_of_range.to_frame()))
```

```text
[case.nii.gz] not evaluated: [case.nii.gz] as_mask expects float values in [0, 1], got range [-7.7988433837890625, 6.132073402404785]. Did you forget to apply a sigmoid before binarizing?
0
```

A float array with fractional values is a probability map and is cut at the threshold of `Mask()`, which requires values in [0, 1]. Values outside that interval usually mean that the network outputs were saved without the sigmoid or softmax activation. The failure happens while the file is loaded, so the whole file is reported as not evaluated and contributes no rows. The remedy is to apply the activation before saving, or to save a thresholded integer mask.

### `label` was passed for a probability map

The following example selects a label on a probability map.

```python
failed = run(Path("data/masks/probability"), Path("data/masks/reference"), registry=MetricRegistry(DICE), normalization=Mask(label=1))
print(len(failed.to_frame()))
```

```text
[subject01_seg.nii.gz] not evaluated: [subject01_seg.nii.gz] as_mask got label=1, which selects one class of an integer-valued label map, but this float array holds fractional, negative or non-finite values (a probability map?). Drop label to threshold it, or pass a label map.
0
```

A probability map has no classes, so `label` cannot select one, and the loader rejects the combination instead of ignoring the argument. The remedy is `Mask(threshold=...)` for a probability map, or a label map when one class is meant ([Segmentation Evaluation](Segmentation-Evaluation#probability-maps)).

### A builder no longer takes `threshold` or `label`

Earlier versions of the MONAI builders accepted `threshold` and `label` for binarization. The following example passes both to `hausdorff95_metric()`.

```python
from iqaevaluator.segmentation_metrics.monai_metrics import hausdorff95_metric

for kwargs in ({"threshold": 0.5}, {"label": 2}):
    try:
        hausdorff95_metric(**kwargs)
    except TypeError as error:
        print(error)
```

```text
hausdorff95_metric() no longer takes 'threshold': binarization is decided by the loader — load masks with normalization.Mask() (Mask(label=k) selects one class).
hausdorff95_metric() no longer takes 'label': binarization is decided by the loader — load masks with normalization.Mask() (Mask(label=k) selects one class).
```

Binarization is the task of the loader, so the builders reject both keywords with a `TypeError` instead of forwarding them to MONAI or ignoring them. The remedy is `Mask(threshold=...)` or `Mask(label=k)` as the normalization strategy of the run, and the builders keep only the arguments of the MONAI metrics themselves ([Selecting Metrics](Selecting-Metrics#configurable-segmentation-metrics)).

### A distance metric is built without a voxel spacing

The following example requests the volume-mode instance of the Hausdorff Distance 95 (HD95) from a registry directly, without a spacing.

```python
direct = MetricRegistry(HAUSDORFF95)
hausdorff = direct.get_metric("hausdorff95", "volume", None)
print(type(hausdorff).__name__)
```

```text
[WARNING] no voxel size available, so this distance is counted in voxels rather than millimetres. Values are comparable between images on the same grid, but not between images recorded at different resolutions.
MonaiSegmentationMetric
```

The distance metrics `hausdorff95`, `assd` and `nsd` convert voxel counts into millimeters only when a spacing is passed, and `boundary_iou` prints a corresponding warning about its band. In a run of `run()` the warning does not occur, because volume mode scores only files that carry a spacing, and slice mode counts in voxels by design. It occurs when a metric is requested from the registry directly or when a builder is used in a custom pipeline without a spacing. The remedy is a file format that records the voxel size, or an explicit `spacing` argument to the builder, which always wins over the spacing of the file ([Segmentation Evaluation](Segmentation-Evaluation#distances-and-spacing)).

## Normalization

### Constant image and degenerate range

The following example writes a constant target volume and a non-constant input and loads the pair with the default strategy.

```python
flat = Path("report/flat")
(flat / "generated").mkdir(parents=True, exist_ok=True)
(flat / "reference").mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(np.full((16, 16, 4), 7, dtype=np.int16), np.eye(4)), str(flat / "reference" / "case.nii.gz"))
noisy = np.random.default_rng(1).integers(0, 100, (16, 16, 4)).astype(np.int16)
nib.save(nib.Nifti1Image(noisy, np.eye(4)), str(flat / "generated" / "case.nii.gz"))
inp, tgt = load_pair(flat / "generated" / "case.nii.gz", flat / "reference" / "case.nii.gz")
print(tgt.tensor.unique().tolist(), inp.tensor.min().item(), inp.tensor.max().item())
```

```text
[case.nii.gz] constant image: every voxel is 7. Kept as 1 instead of scaled, so a filled mask stays filled.
[case.nii.gz] degenerate range: the scale collapsed to 7 although the image is not constant (raw min 0, max 99). Values are clipped to [0, 1] as-is instead of scaled.
[1.0] 0.0 1.0
```

A range whose lower and upper bound coincide cannot be scaled. The warning `constant image` names a file in which every voxel has the same value, which is kept as that value clipped to [0, 1], so that a filled mask stays filled. The warning `degenerate range` names a file that is not constant but received a collapsed range, which happens when a constant target hands its range to the input in an FR evaluation. The values of that input are clipped to [0, 1] without scaling, so the scores of the pair do not describe image quality. A constant target usually indicates a wrong file, an empty export or a slice taken from outside the body, and the pair should be checked before its scores are used ([Normalization](Normalization#the-mapping)).

### Unknown normalization name

The following example asks for a strategy by a name that does not exist.

```python
from iqaevaluator.normalization import normalizer_from_name

try:
    normalizer_from_name("zscore")
except ValueError as error:
    print(error)
```

```text
'zscore' is not a normalization strategy. Choose one of: minmax, percentile, raw, mask.
```

The function `normalizer_from_name()` knows the four names in `NORMALIZER_NAMES` and builds each strategy with its default parameters. A strategy with other parameters, such as `Percentile(1, 99)` or `Mask(label=2)`, and a custom strategy are passed as objects to `ImageLoader`, to `load_pair()` or to the argument `normalization` of `run()` ([Normalization](Normalization#strategies)).

## Aggregation

### `aggregate_volumes()` refuses the result

The following example calls `aggregate_volumes()` on a result scored in volume mode and on a slice-mode result without the count metrics.

```python
pair = (Path("data/masks/predicted"), Path("data/masks/reference"))
whole = run(*pair, registry=MetricRegistry(DICE), mode="volume", normalization=Mask())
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

The method condenses per-slice voxel counts into per-volume ratios, so it needs a slice-mode result that contains `v_pred`, `v_gt` and `tp`. A volume-mode result already holds one row per volume and is read with `to_frame()`. When the counts are missing, the remedy is to register `V_PRED`, `V_GT` and `TP` next to the other segmentation metrics and to run again. When a count failed on some slices, the method prints a message that begins with `Volume-level numbers are incomplete for` and leaves the totals of the affected volumes empty ([Segmentation Evaluation](Segmentation-Evaluation#aggregating-slice-results)).

## Metric Configuration

### Unknown DreamSim type or patch model for an unsupported type

The following example builds two invalid DreamSim specifications.

```python
from iqaevaluator.metrics import dreamsim_spec

for kwargs in ({"dreamsim_type": "vit_large"}, {"dreamsim_type": "clip_vitb32", "use_patch_model": True}):
    try:
        dreamsim_spec(**kwargs)
    except ValueError as error:
        print(error)
```

```text
unknown dreamsim_type 'vit_large' — valid types are: ensemble, dino_vitb16, clip_vitb32, open_clip_vitb32, dinov2_vitb14, synclr_vitb16
use_patch_model is only available for dino_vitb16 and dinov2_vitb14, not for 'clip_vitb32'
```

Both checks run when the specification is built, before any weights are loaded. The remedy is one of the six listed types, and `use_patch_model=True` only together with `dino_vitb16` or `dinov2_vitb14` ([Selecting Metrics](Selecting-Metrics#dreamsim)).

## Environment

### Out of memory on the graphics processing unit

A metric that runs out of memory on the graphics processing unit (GPU) fails for its batch, and the message carries the text of PyTorch after the prefix of the evaluator. No example on this page reproduces it.

```text
[<path>] metric '<name>' batch failed: CUDA out of memory. ...
```

The slice evaluator passes up to 32 slices per batch to every metric, which is the module constant `BATCH_SIZE` of `iqaevaluator.iqa_evaluator`. The constant is read at the time of the run, so it is lowered by assigning the module attribute before the evaluators run.

<!-- example: norun -->
```python
import iqaevaluator.iqa_evaluator as iqa_evaluator

iqa_evaluator.BATCH_SIZE = 8
```

Large slices, metrics with three channels and the DreamSim ensemble need the most memory. In volume mode the whole volume is one sample, and no batch size applies ([Scoring Modes](Scoring-Modes#slice-mode)).

### A metric fails on first use without network access

Metrics backed by pyiqa, the Contrastive Language-Image Pre-training (CLIP) backbone of the CLIP-based metrics and DreamSim download their weights on the first use of the metric ([Installation](Installation#model-weights)). Without network access, the download fails inside the first call of the metric, and the evaluator reports the batch with the error of the download library after the prefix `batch failed`. No example on this page reproduces it.

```text
[<path>] metric '<name>' batch failed: <error of the download>
```

The value of that metric stays empty for the batch, the same message repeats for every further batch and file, and the remaining metrics are computed. The remedy is a first run with network access, after which the weights lie in the torch hub cache of the user or in `models/dreamsim` and are read from there. A machine without network access is prepared by copying these directories from a machine that has completed a first run.

### Weights not found because of the working directory

The following message appears when `radimagenet_lpips` is registered and the current working directory is not the repository root. The message was copied from a run outside the repository and is not reproduced by an example on this page.

```text
[<path>] metric 'radimagenet_lpips' batch failed: [Errno 2] No such file or directory: 'models/RadImageNet_pytorch/ResNet50.pt'
```

The paths in `iqaevaluator/constants.py` are relative and resolve against the current working directory. These are `RESNET50` for the RadImageNet weights, `DREAMSIM_CACHE` for the DreamSim weights and `REPORT` for the default path of `generate_report()`. A script started from another directory therefore does not find the tracked weights file, DreamSim downloads its weights a second time into a new `models/dreamsim`, and `generate_report()` writes into a new `report/` directory. The remedy is to run every command from the repository root, as described in [Installation](Installation#working-directory).
