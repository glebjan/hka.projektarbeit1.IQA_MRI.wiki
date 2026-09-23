# Loading Images

This page describes how the framework reads image files, which tensor it produces from them, how it pairs input files with target files by name, and how the image loader is used directly. The examples use the mock files under `data/`, which stand for the user's own images.

## Supported Formats

The file extension selects one of four decoders. Each decoder returns the raw intensities of the file together with the voxel spacing, if the format stores one, and a flag that states whether the depth axis is a real spatial axis. The extension is compared case-insensitively, and a file with any other extension is rejected with a `ValueError` whose message reads `Unsupported format: <path>`. The following table lists the supported extensions with their decoder library, the decoding steps, the source of the voxel spacing and the condition under which a file counts as a volume.

| Extension | Decoder library | Decoding steps | Spacing source | Volumetric when |
|---|---|---|---|---|
| `.png`, `.jpg`, `.jpeg` | Pillow | Grayscale modes converted to 8-bit grayscale (`uint8`), all other modes converted to 8-bit red-green-blue (RGB), depth axis of size one added | None | Never |
| `.dcm` | pydicom | `RescaleSlope` and `RescaleIntercept` applied (result `float32`), `MONOCHROME1` inverted, color images converted to luminance, `WindowCenter` and `WindowWidth` ignored | `SliceThickness` and `PixelSpacing` | More than one frame, spacing present and neither `FrameTime` nor `CineRate` set |
| `.nii`, `.nii.gz` | nibabel | Reorientation with `as_closest_canonical`, stored data type kept, 3D arrays transposed from (X, Y, Z) to (Z, X, Y), 4D arrays flattened over time and depth | Header voxel sizes, reordered to (dz, dx, dy) for 3D arrays, none for 4D arrays | 3D array with more than one slice, never for 4D arrays |
| `.nrrd`, `.mha`, `.mhd` | SimpleITK | Stored data type kept, 2D arrays given a depth axis of size one, files with more than one component per pixel refused | Image spacing, reordered from (x, y, z) to the array axes | 3D array with more than one slice and a spacing |

Portable Network Graphics (PNG) and Joint Photographic Experts Group (JPEG) files carry no geometry, so every such image is a single slice without spacing. Their color handling is described in [Color Images](#color-images). Digital Imaging and Communications in Medicine (DICOM) files are converted into the physical units of the modality, for example Hounsfield units (HU) in computed tomography (CT). The display window stored in `WindowCenter` and `WindowWidth` is deliberately not read, because it controls how a viewer shows the image and not what the image contains. A multi-frame DICOM file with `FrameTime` or `CineRate` is a time series and not a volume. For Neuroimaging Informatics Technology Initiative (NIfTI) files, the reorientation to the closest canonical orientation makes the axis order independent of how the file was stored. An integer label map keeps its integer type, because nibabel returns the stored data type instead of converting to floating point. A 4D NIfTI file mixes time and depth in one axis, so no single voxel size describes that axis, and the file is treated as a stack of slices without spacing. Nearly Raw Raster Data (NRRD) and MetaImage files (`.mha`, `.mhd`) are read with SimpleITK, whose spacing order (x, y, z) is reversed to match the array axes.

## Tensor Contract

Every loaded image has the depth axis first. The raw array has the shape `(D, H, W)` for a grayscale image and `(D, H, W, 3)` for a color image, and the tensor has the shape `(D, C, H, W)` with `C` equal to 1 or 3, where a two-dimensional image has the depth one. Under every normalization strategy except `Raw()`, the tensor is `float32` with values in [0, 1]. `Raw()` keeps the decoded data type and does not scale, and `Mask()` produces exactly the values 0 and 1. Two derived tensors serve the metrics. The tensor `gray_tensor` has one channel and `rgb_tensor` has three, so they have the shapes `(D, 1, H, W)` and `(D, 3, H, W)` for every image. The voxel spacing is a tuple `(depth, height, width)` in millimeters, ordered like the array axes. For a NIfTI volume transposed to (Z, X, Y), it therefore holds (dz, dx, dy). [Normalization](Normalization) describes the strategies in detail.

## The Image Loader

The class `ImageLoader` takes a path and an optional normalization strategy (default `MinMax()`). The constructor only checks the extension, and the file is decoded on the first access to one of its properties. The property `raw` returns the decoded array in its stored data type, `raw_range` its minimum and maximum, and `intensity_range` the range that the normalization strategy maps onto [0, 1] (`None` under `Raw()` and `Mask()`). The property `channels` returns 1 for a grayscale image and 3 for a color image. The property `tensor` returns the normalized tensor with the channels of the file, `gray_tensor` and `rgb_tensor` return it with one and three channels, `spacing` returns the voxel spacing or `None`, and `is_volumetric` states whether the depth axis is a real spatial axis with more than one slice. The property `empty_slice_mask` marks the slices that carry nothing to score according to the rules of the normalization strategy, and the method `log_tensor_shape()` prints the file name with the tensor shape and returns the shape.

The following example loads a NIfTI volume of 12 slices.

```python
from pathlib import Path
from iqaevaluator.image_loader import ImageLoader

volume = ImageLoader(Path("data/reference/subject01_t1.nii.gz"))
print(tuple(volume.tensor.shape), volume.spacing, volume.is_volumetric)
print(volume.raw.dtype, volume.empty_slice_mask.nonzero().flatten().tolist())
print(volume.raw_range)
```

```text
(12, 1, 128, 128) (3.0, 0.8999999761581421, 0.8999999761581421) True
int16 [0, 11]
IntensityRange(lo=0.0, hi=1254.0)
```

The volume keeps its stored type `int16`, and slices 0 and 11 hold no content. The in-plane spacing of 0.9 mm appears as 0.8999999761581421, because the NIfTI header stores voxel sizes in single precision.

The raw range of a DICOM file reflects the rescale parameters. The mock CT slice stores unsigned values between 24 and 1085 together with `RescaleIntercept` of -1024, so the decoded intensities are in HU and the background of air lies at -1000.

```python
ct = ImageLoader(Path("data/dicom/ct_slice.dcm"))
print(tuple(ct.tensor.shape), ct.spacing, ct.is_volumetric, ct.raw.dtype)
print(ct.raw_range)
```

```text
(1, 1, 128, 128) (2.5, 0.7, 0.7) False float32
IntensityRange(lo=-1000.0, hi=61.0)
```

A single DICOM slice has a spacing but only one frame, so it is not volumetric. The same volume stored as NRRD decodes to the same tensor as the NIfTI file.

```python
import torch

nrrd = ImageLoader(Path("data/other/subject01_t1.nrrd"))
print(torch.equal(nrrd.tensor, volume.tensor), nrrd.spacing)
```

```text
True (3.0, 0.9, 0.9)
```

The spacing of the NRRD file is exactly 0.9 mm, while the NIfTI header yields 0.8999999761581421. Volume mode compares the spacing of input and target for equality, so a NIfTI input and an NRRD target of the same grid are rejected there. Input and target of one evaluation are therefore best stored in the same format.

A 4D NIfTI file is loaded as a flat stack of slices without spacing and is never volumetric, so it can only be scored in slice mode.

```python
series = ImageLoader(Path("data/other/timeseries_4d.nii.gz"))
print(tuple(series.tensor.shape), series.spacing, series.is_volumetric)
```

```text
(18, 1, 64, 64) None False
```

A PNG image becomes a single slice, and its RGB tensor repeats the channel.

```python
png = ImageLoader(Path("data/png/reference/case01.png"))
print(tuple(png.tensor.shape), tuple(png.rgb_tensor.shape), png.raw.dtype, png.spacing)
```

```text
(1, 1, 128, 128) (1, 3, 128, 128) uint8 None
```

The function `load_pair(input_path, target_path, normalizer)` loads an input and its target on one intensity scale and returns them in the order `(input, target)`. The target is scaled by the normalization strategy, and the input is scaled by the range of the target. [Core Concepts](Core-Concepts#data-flow) shows `load_pair()` in the evaluation path, and [Normalization](Normalization) explains the coupling.

## Color Images

Color is kept only for PNG and JPEG files. Pillow reports a mode for every image, and the modes `1`, `L`, `I`, `I;16`, `I;16B`, `F`, `LA` and `La` are converted to 8-bit grayscale, which drops an alpha channel. Every other mode, including RGB, RGB with alpha, palette images and CMYK, is converted to 8-bit RGB. A PNG or JPEG file is therefore either a grayscale image with the raw shape `(1, H, W)` or a color image with the raw shape `(1, H, W, 3)`. DICOM files with an RGB photometric interpretation are reduced to their luminance during decoding, and NRRD or MetaImage files with more than one component per pixel are refused, because the framework offers no rule for scoring a vector image of a medical format.

The following table lists what the three tensors of an image contain for grayscale and for color input.

| Property | Grayscale input | Color input |
|---|---|---|
| `tensor` | `(D, 1, H, W)`, the normalized intensities | `(D, 3, H, W)`, the normalized color channels |
| `gray_tensor` | `(D, 1, H, W)`, identical to `tensor` | `(D, 1, H, W)`, the luma of the normalized channels |
| `rgb_tensor` | `(D, 3, H, W)`, the single channel repeated three times | `(D, 3, H, W)`, identical to `tensor` |

The luma is the weighted sum of the channels with the weights 0.299, 0.587 and 0.114. These are the weights of the Pillow conversion to grayscale, so the raw luma of a color file equals the raw values of a grayscale copy of the same picture up to the rounding of Pillow. The normalized tensors of the two files still differ, because the color file is scaled on the range of all its channels and the grayscale copy on its own range. The luma is computed from the normalized channels. Because the weights sum to one, this equals scaling the luma of the raw channels, and the intensity range still comes from the whole color image. The function `to_luma(raw)` in `iqaevaluator.image_loader` applies the same weights to a raw array of the shape `(D, H, W, 3)` and returns a grayscale array unchanged. Which of the two derived tensors a metric receives is fixed by its metric specification, as described in [Metric Catalog](Metric-Catalog#channels).

```python
from iqaevaluator.image_loader import to_luma

house = ImageLoader(Path("data/png/color/reference/house01.png"))
print(house.channels, house.raw.shape, tuple(house.tensor.shape))
print(tuple(house.gray_tensor.shape), tuple(house.rgb_tensor.shape), to_luma(house.raw).shape)
```

```text
3 (1, 128, 128, 3) (1, 3, 128, 128)
(1, 1, 128, 128) (1, 3, 128, 128) (1, 128, 128)
```

A pair of one color image and one grayscale image cannot be compared channel by channel. The function `load_pair()` detects this case and compares both images on luma with one channel. The switch happens before any scaling, so the intensity range of the target comes from the same values that are compared later. The usual cause of such a pair is a difference in file format and not a color error, and repeating the grayscale side three times would count small differences between the channels of the color side, for example after JPEG compression, as color deviations. The function prints a message with both file names.

```python
from iqaevaluator.image_loader import load_pair

mixed_input, mixed_target = load_pair(Path("data/png/mixed/generated/house01.png"),
                                      Path("data/png/mixed/reference/house01.png"))
print(mixed_input.channels, mixed_target.channels)
```

```text
[house01.png vs house01.png] one image is colour and the other greyscale — both are compared on luma (one channel).
1 1
```

Two loaders created separately keep their own channels. The evaluator compares the tensor shapes of input and target and rejects the pair, and its message names the axis that differs.

```python
from iqaevaluator.evaluator_factory import build_evaluator
from iqaevaluator.metrics import MetricRegistry, PSNR

separate_input = ImageLoader(Path("data/png/mixed/generated/house01.png"))
separate_target = ImageLoader(Path("data/png/mixed/reference/house01.png"))
try:
    build_evaluator(separate_input, separate_target, MetricRegistry(PSNR))
except ValueError as exc:
    print(exc)
```

```text
shape mismatch: input (1, 3, 128, 128) vs target (1, 1, 128, 128) — differing: channels (3 vs 1). Use load_pair() to build the pair; it puts a mixed colour/greyscale pair on one channel.
```

## Pairing Inputs with Targets

The function `list_images()` walks a directory recursively and keeps every file with a supported extension in sorted order. The function `find_matching_target(input_path, targets)` pairs one input file with one of the candidate target files. It removes all extensions from both names by keeping the part before the first dot (`name.split(".")[0]`), so `subject01_t1.nii.gz` becomes `subject01_t1`. Among all candidates it chooses the one whose name shares the longest common prefix with the input name, and it accepts the match only when that prefix is at least four characters long. Otherwise it returns `None`, and the function `run()` of [Quick Start](Quick-Start#evaluating-a-directory) evaluates such an input without a target, as a No-Reference (NR) evaluation.

The pairing does not check whether one target matches several inputs or whether a target matches no input. The directory `data/pitfalls/generated` contains the files `subject01_t1.nii.gz` and `subject01_t1_v2.nii.gz`, and `data/reference` contains `subject01_t1.nii.gz` and `subject02_t1.nii.gz`.

The function `find_matching_target()` shows the pairing directly. The name `subject01_t1_v2` shares 12 characters with `subject01_t1` but only 8 with `subject02_t1`, so both inputs are compared with the same target.

```python
from iqaevaluator.image_loader import find_matching_target, list_images

targets = list_images(Path("data/reference"))
for path in list_images(Path("data/pitfalls/generated")):
    print(path.name, "->", find_matching_target(path, targets).name)
```

```text
subject01_t1.nii.gz -> subject01_t1.nii.gz
subject01_t1_v2.nii.gz -> subject01_t1.nii.gz
```

The variant `subject01_t1_v2` is thus scored against `subject01_t1`, and `subject02_t1` is never evaluated, without any message. Each generated file should therefore carry exactly the base name of its target, and variants of one model belong in separate directories, one directory per model or setting.

## Surveying a Dataset

The function `analyze()` in the module `iqaevaluator.data` loads every supported file under a path with the default normalization, prints the tensor shape of each file and a summary of the shapes, and writes a table with the columns `path`, `depth`, `channels`, `height` and `width`, where `channels` is 1 for grayscale and 3 for color files, as a file of comma-separated values (CSV). Files that cannot be loaded are reported with `load failed` and skipped. A survey of this kind reveals inconsistent slice counts or image sizes before an evaluation.

```python
from iqaevaluator.data import analyze

shapes = analyze(Path("data/reference"), Path("report/tensor_sizes.csv"))
```

```text
[subject01_t1.nii.gz] tensor size: (12, 1, 128, 128)
[subject02_t1.nii.gz] tensor size: (12, 1, 128, 128)

2 images
unique (D,1,H,W) shapes: 1
...
Shapes table written: report/tensor_sizes.csv
```

The module is called as a function from Python, because running it as a script with `python -m iqaevaluator.data` does not perform the survey.
