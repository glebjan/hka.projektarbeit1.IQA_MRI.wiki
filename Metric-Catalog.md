# Metric Catalog

This page describes every metric that can be registered. It covers 18 image quality metrics in `BUILTIN_METRICS`, the separately registered metric DreamSim and 11 segmentation metrics in `SEGMENTATION_METRICS`. Full-Reference (FR) metrics compare the input with a target, No-Reference (NR) metrics assess the input alone, and segmentation metrics compare a predicted mask with a reference mask. [Selecting Metrics](Selecting-Metrics) shows how the metrics are registered for a run.

## Properties of All Metrics

The following table lists every metric in the order of the report with its constant, family, requirement for a target, the channel layout of the tensor it receives, the direction of better values, the supported scoring modes and the backend that computes it. The direction "not ranked" marks values that describe a size or a count rather than a quality.

| Name | Constant | Family | Target | Channels | Direction | Slice | Volume | Backend |
|---|---|---|---|---|---|---|---|---|
| `psnr` | `PSNR` | Signal-based FR | Yes | gray | higher | Yes | Yes | pyiqa in slice mode, MONAI in volume mode |
| `ssim` | `SSIM` | Signal-based FR | Yes | gray | higher | Yes | Yes | pyiqa in slice mode, MONAI in volume mode |
| `lpips` | `LPIPS` | Learning-based FR | Yes | rgb | lower | Yes | No | pyiqa |
| `dists` | `DISTS` | Learning-based FR | Yes | rgb | lower | Yes | No | pyiqa |
| `radimagenet_lpips` | `RADIMAGENET_LPIPS` | Learning-based FR | Yes | rgb | lower | Yes | No | pyiqa plugin |
| `fsim` | `FSIM` | Signal-based FR | Yes | rgb | higher | Yes | No | pyiqa |
| `gmsd` | `GMSD` | Signal-based FR | Yes | rgb | lower | Yes | No | pyiqa |
| `vsi` | `VSI` | Signal-based FR | Yes | rgb | higher | Yes | No | pyiqa |
| `clipiqa` | `CLIPIQA` | NR | No | rgb | higher | Yes | No | pyiqa |
| `clip_iqa_lung` | `CLIP_IQA_LUNG` | NR | No | rgb | higher | Yes | No | pyiqa plugin |
| `clip_iqa_brain` | `CLIP_IQA_BRAIN` | NR | No | rgb | higher | Yes | No | pyiqa plugin |
| `brisque` | `BRISQUE` | NR | No | rgb | lower | Yes | No | pyiqa |
| `niqe` | `NIQE` | NR | No | rgb | lower | Yes | No | pyiqa |
| `musiq` | `MUSIQ` | NR | No | rgb | higher | Yes | No | pyiqa |
| `maniqa` | `MANIQA` | NR | No | rgb | higher | Yes | No | pyiqa |
| `paq2piq` | `PAQ2PIQ` | NR | No | rgb | higher | Yes | No | pyiqa |
| `piqe` | `PIQE` | NR | No | rgb | lower | Yes | No | pyiqa |
| `ilniqe` | `ILNIQE` | NR | No | rgb | lower | Yes | No | pyiqa |
| `dreamsim` | `DREAMSIM` | Learning-based FR | Yes | rgb | lower | Yes | No | DreamSim |
| `dice` | `DICE` | Segmentation | Yes | gray | higher | Yes | Yes | MONAI |
| `hausdorff95` | `HAUSDORFF95` | Segmentation | Yes | gray | lower | Yes | Yes | MONAI |
| `nsd` | `NSD` | Segmentation | Yes | gray | higher | Yes | Yes | MONAI |
| `assd` | `ASSD` | Segmentation | Yes | gray | lower | Yes | Yes | MONAI |
| `panoptic_quality` | `PANOPTIC_QUALITY` | Segmentation | Yes | gray | higher | Yes | Yes | MONAI |
| `boundary_iou` | `BOUNDARY_IOU` | Segmentation | Yes | gray | higher | Yes | Yes | Own function |
| `vs` | `VS` | Segmentation | Yes | gray | higher | Yes | Yes | Own function |
| `vs_signed` | `VS_SIGNED` | Segmentation | Yes | gray | not ranked | Yes | Yes | Own function |
| `v_pred` | `V_PRED` | Segmentation | Yes | gray | not ranked | Yes | Yes | Own function |
| `v_gt` | `V_GT` | Segmentation | Yes | gray | not ranked | Yes | Yes | Own function |
| `tp` | `TP` | Segmentation | Yes | gray | not ranked | Yes | Yes | Own function |

The channel layout is explained in [Channels](#channels) below. The segmentation metrics mark their target requirement like FR metrics, with a predicted mask as input and a reference mask as target. The same properties can be read from the metric specifications (`MetricSpec`) directly. The following example generates the table from the attributes `reference`, `channels`, `direction`, `slice_mode` and `volume_mode`, where a scoring mode counts as supported when its attribute is a `ModeSupport`.

```python
import pandas as pd
from iqaevaluator.metrics import BUILTIN_METRICS, DREAMSIM, SEGMENTATION_METRICS, ModeSupport

rows = [
    {
        "name": spec.name,
        "reference": spec.reference,
        "channels": spec.channels,
        "direction": spec.direction,
        "slice": isinstance(spec.slice_mode, ModeSupport),
        "volume": isinstance(spec.volume_mode, ModeSupport),
    }
    for spec in BUILTIN_METRICS + (DREAMSIM,) + SEGMENTATION_METRICS
]
print(pd.DataFrame(rows).to_string(index=False))
```

```text
             name  reference channels        direction  slice  volume
             psnr       True     gray higher_is_better   True    True
             ssim       True     gray higher_is_better   True    True
            lpips       True      rgb  lower_is_better   True   False
            dists       True      rgb  lower_is_better   True   False
radimagenet_lpips       True      rgb  lower_is_better   True   False
             fsim       True      rgb higher_is_better   True   False
             gmsd       True      rgb  lower_is_better   True   False
              vsi       True      rgb higher_is_better   True   False
          clipiqa      False      rgb higher_is_better   True   False
    clip_iqa_lung      False      rgb higher_is_better   True   False
   clip_iqa_brain      False      rgb higher_is_better   True   False
          brisque      False      rgb  lower_is_better   True   False
             niqe      False      rgb  lower_is_better   True   False
            musiq      False      rgb higher_is_better   True   False
           maniqa      False      rgb higher_is_better   True   False
          paq2piq      False      rgb higher_is_better   True   False
             piqe      False      rgb  lower_is_better   True   False
           ilniqe      False      rgb  lower_is_better   True   False
         dreamsim       True      rgb  lower_is_better   True   False
             dice       True     gray higher_is_better   True    True
      hausdorff95       True     gray  lower_is_better   True    True
              nsd       True     gray higher_is_better   True    True
             assd       True     gray  lower_is_better   True    True
 panoptic_quality       True     gray higher_is_better   True    True
     boundary_iou       True     gray higher_is_better   True    True
               vs       True     gray higher_is_better   True    True
        vs_signed       True     gray       not_ranked   True    True
           v_pred       True     gray       not_ranked   True    True
             v_gt       True     gray       not_ranked   True    True
               tp       True     gray       not_ranked   True    True
```

### Channels

The channel layout of a metric specification is a requirement on the shape of the tensor, not a decision about color. The layout `gray` delivers one channel, which is the normalized image for a grayscale file and its luma for a color file. The layout `rgb` delivers three channels, which are the normalized color channels of a color file or the single channel of a grayscale file repeated three times, because most learned backends expect three input channels. Whether chrominance enters a score is decided by the backend implementation of each metric and not by the framework. A deviation in color at equal luma is therefore invisible to every metric with the layout `gray`, and a metric with the layout `rgb` may or may not respond to it. [Loading Images](Loading-Images#color-images) describes how color files are decoded and how a pair of a color and a grayscale image is handled.

## Signal-Based Full-Reference Metrics

The signal-based FR metrics compare the intensities or hand-crafted features of input and target without a trained network.

The Peak Signal-to-Noise Ratio (PSNR, `psnr`) is the logarithmic ratio of the squared dynamic range to the Mean Squared Error (MSE) between input and target, expressed in decibels. Higher values are better, and the slice backend pyiqa caps the value for identical slices at 80 dB. Because PSNR treats every pixel independently, images with the same MSE can differ strongly in perceived quality, and its value depends on the intensity range defined by the [normalization strategy](Normalization) ([Wang and Bovik 2009](https://doi.org/10.1109/MSP.2008.930649)).

The Structural Similarity Index Measure (SSIM, `ssim`) compares luminance, contrast and structure of input and target in local windows and reaches its maximum of 1 only for identical images ([Wang et al. 2004](https://doi.org/10.1109/TIP.2003.819861)). In volume mode MONAI computes SSIM with a three-dimensional window, so its values are not comparable with those of slice mode ([Scoring Modes](Scoring-Modes)).

The Feature Similarity Index Measure (FSIM, `fsim`) compares phase congruency and gradient magnitude and weights each position with its phase congruency, so edges and other salient structures contribute more than homogeneous areas. Higher values are better, with a maximum of 1 ([Zhang et al. 2011](https://doi.org/10.1109/TIP.2011.2109730)).

The Gradient Magnitude Similarity Deviation (GMSD, `gmsd`) computes a local similarity map of the gradient magnitudes and reports its standard deviation. It is a distortion measure, so lower values are better and identical images yield 0 ([Xue et al. 2014](https://doi.org/10.1109/TIP.2013.2293423)).

The Visual Saliency Induced Index (VSI, `vsi`) uses visual saliency both as a feature of local quality and as a weight when the local values are pooled, complemented by gradient magnitude and chrominance. Higher values are better ([Zhang, Shen and Li 2014](https://doi.org/10.1109/TIP.2014.2346028)). The chrominance terms carry no information for gray images replicated to three channels.

## Learning-Based Full-Reference Metrics

The learning-based FR metrics measure the distance between input and target in the feature space of a pretrained network. All four are distances, so lower values are better and identical images yield 0.

The Learned Perceptual Image Patch Similarity (LPIPS, `lpips`) compares normalized activations of several layers of a classification network and weights them with linear weights calibrated on human similarity judgments ([Zhang et al. 2018](https://doi.org/10.1109/CVPR.2018.00068)). The framework uses the pyiqa default with an AlexNet backbone.

The Deep Image Structure and Texture Similarity (DISTS, `dists`) combines texture and structure similarity of VGG16 feature maps and tolerates the resampling of a texture that an alignment-based metric would penalize ([Ding et al. 2022](https://doi.org/10.1109/TPAMI.2020.3045810)).

The metric `radimagenet_lpips` follows the construction of LPIPS with a ResNet50 backbone pretrained on RadImageNet, a dataset of computed tomography (CT), magnetic resonance imaging (MRI) and ultrasound images ([Mei et al. 2022](https://doi.org/10.1148/ryai.210315)). The framework uses it in its uncalibrated form, which sums the squared differences of the normalized features of five network stages without learned layer weights, so its values are not on the scale of `lpips`. The backbone weights are loaded from `models/RadImageNet_pytorch/ResNet50.pt` ([Installation](Installation#model-weights)).

DreamSim (`dreamsim`) is the cosine distance between the concatenated embeddings of the DINO, Contrastive Language-Image Pre-training (CLIP) and OpenCLIP backbones, fine-tuned with Low-Rank Adaptation (LoRA) on human judgments of synthetic image triplets ([Fu et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9f09f316a3eaf59d9ced5ffaefe97e0f-Abstract-Conference.html)). With the default normalized embeddings its values lie roughly between 0 and 1. It weighs layout and shape more than pixel-level texture, and the resizing of each slice to 224 by 224 pixels removes fine detail such as noise texture and thin edges. Its configurations are described in [Selecting Metrics](Selecting-Metrics#dreamsim).

## No-Reference Metrics

The NR metrics assess the input without a target. Statistical metrics compare the input with a model of undistorted natural images, and learned metrics were trained on natural photographs with human quality ratings.

CLIP Image Quality Assessment (CLIP-IQA, `clipiqa`) computes the similarity of the image to an antonymous pair of text prompts in the CLIP embedding space and turns both similarities into a probability with a softmax. The value lies between 0 and 1, and higher values mean a closer match to the positive prompt ([Wang, Chan and Loy 2023](https://doi.org/10.1609/aaai.v37i2.25353), CLIP backbone by [Radford et al. 2021](https://proceedings.mlr.press/v139/radford21a.html)).

The metrics `clip_iqa_lung` and `clip_iqa_brain` apply the same principle with a frozen CLIP RN50 backbone and five organ-specific prompt pairs each. The softmax is taken within each pair, and the probability of the positive prompt is averaged over the five pairs, so the value lies between 0 and 1 and higher values are better. The backbone itself is not trained on medical images, and only the prompts are specific to the organ. The following table lists the prompt pairs as defined in `clip_iqa_medical.py`.

| Organ | Positive prompt | Negative prompt |
|---|---|---|
| Lung | Sharp pulmonary structures | Blurry pulmonary structures |
| Lung | Clear lung tissue | Noisy lung tissue |
| Lung | Well-defined bronchi | Indistinct bronchi |
| Lung | High contrast lung scan | Low contrast lung scan |
| Lung | Artifact-free lung MRI | Artifact-degraded lung MRI |
| Brain | Sharp brain structures | Blurry brain structures |
| Brain | Clear white matter | Noisy white matter |
| Brain | Well-defined cortical boundaries | Indistinct cortical boundaries |
| Brain | High contrast brain scan | Low contrast brain scan |
| Brain | Artifact-free brain MRI | Artifact-degraded brain MRI |

The Blind/Referenceless Image Spatial Quality Evaluator (BRISQUE, `brisque`) describes an image by 36 natural scene statistics of locally normalized luminance coefficients and maps them to a quality score with a support vector regression trained on subjective ratings of distorted images. Lower values are better, and its dependence on the distortion types seen in training limits its transfer to other image domains ([Mittal, Moorthy and Bovik 2012](https://doi.org/10.1109/TIP.2012.2214050)).

The Natural Image Quality Evaluator (NIQE, `niqe`) fits a multivariate Gaussian model to the same kind of statistics and reports its distance from a model of undistorted natural images. It needs neither distorted training images nor subjective ratings, and lower values are better ([Mittal, Soundararajan and Bovik 2013](https://doi.org/10.1109/LSP.2012.2227726)).

The Integrated Local Natural Image Quality Evaluator (IL-NIQE, `ilniqe`) extends NIQE by gradient, log-Gabor and color statistics and models the test image patch by patch instead of globally. Lower values are better ([Zhang, Zhang and Bovik 2015](https://doi.org/10.1109/TIP.2015.2426416)).

The Perception-based Image Quality Evaluator (PIQE, `piqe`) estimates distortion in spatially active blocks of 16 by 16 pixels and pools the block scores into one value. Low values mean good quality. The original publication states the score between 0 and 1, whereas the pyiqa implementation used by the framework reports it between 0 and 100 ([Venkatanath et al. 2015](https://doi.org/10.1109/NCC.2015.7084843)).

The Multi-scale Image Quality Transformer (MUSIQ, `musiq`) processes the image at its native resolution and aspect ratio as a sequence of patches on several scales. The pyiqa default model is trained on the KonIQ-10k ratings, and higher values are better ([Ke et al. 2021](https://doi.org/10.1109/ICCV48922.2021.00510)).

The Multi-dimension Attention Network for No-Reference Image Quality Assessment (MANIQA, `maniqa`) extracts features with a Vision Transformer and strengthens them with attention across channels and space. It was designed for images restored by generative adversarial networks, and higher values are better ([Yang et al. 2022](https://doi.org/10.1109/CVPRW56347.2022.00126)).

PaQ-2-PiQ (`paq2piq`) predicts global and local quality with a ResNet-18 trained on about 40,000 real distorted pictures and 120,000 patches of them. Higher values are better ([Ying et al. 2020](https://doi.org/10.1109/CVPR42600.2020.00363)).

## Segmentation Metrics

The segmentation metrics compare a predicted mask with a reference mask and require binary masks loaded with the normalization strategy `Mask()`. Only `panoptic_quality` also accepts integer instance maps loaded with `Raw()`. When exactly one mask is empty, `dice`, `nsd`, `panoptic_quality`, `boundary_iou` and `vs` score 0, while `hausdorff95` and `assd` stay empty because no finite distance exists. When both masks are empty, every quality score stays empty, and the voxel counts described below are 0. [Segmentation Evaluation](Segmentation-Evaluation) describes the loading of masks and the handling of empty masks in detail.

The Dice Similarity Coefficient (DSC, `dice`) is twice the intersection of both masks divided by the sum of their sizes. It lies between 0 and 1, and higher values are better. Every misplaced voxel counts equally regardless of its distance to the boundary, so the interior dominates the value for large structures while single voxels change it strongly for small structures ([Maier-Hein et al. 2024](https://doi.org/10.1038/s41592-023-02151-z)).

The Hausdorff Distance 95 (HD95, `hausdorff95`) takes, in both directions, the 95th percentile of the shortest distances between the boundaries and reports the larger of the two values. Lower values are better. Unlike the plain Hausdorff distance ([Huttenlocher et al. 1993](https://doi.org/10.1109/34.232073)), it ignores isolated outlier voxels ([Maier-Hein et al. 2024](https://doi.org/10.1038/s41592-023-02151-z)).

The Normalized Surface Dice (NSD, `nsd`) measures the share of both boundaries that lies within a tolerance of the other boundary. It lies between 0 and 1, and higher values are better. The tolerance reflects the accepted uncertainty of the reference annotation and defaults to one unit ([Nikolov et al. 2021](https://doi.org/10.2196/26151), [Maier-Hein et al. 2024](https://doi.org/10.1038/s41592-023-02151-z)).

The Average Symmetric Surface Distance (ASSD, `assd`) averages all shortest distances from each boundary to the other one. Lower values are better, and the value reacts far less to a single outlier than a Hausdorff distance ([Maier-Hein et al. 2024](https://doi.org/10.1038/s41592-023-02151-z)).

The Boundary Intersection over Union (BIoU, `boundary_iou`) restricts the intersection over union (IoU) to a band along the contour of each mask, whose width is 2 % of the image diagonal by default. It lies between 0 and 1, and higher values are better. Because only the band counts, a given boundary error costs a large object as much as a small one ([Cheng et al. 2021](https://doi.org/10.1109/CVPR46437.2021.01508)). The framework implements it with its own function, which measures the band in voxels in slice mode and in physical units in volume mode.

The Panoptic Quality (PQ, `panoptic_quality`) evaluates instances instead of voxels. A predicted instance counts as matched when its intersection over union with a reference instance exceeds 0.5, and the score is the product of the mean overlap of the matched instances and a detection score over matched, unmatched predicted and unmatched reference instances. It lies between 0 and 1, and higher values are better. A binary mask counts as one instance ([Kirillov et al. 2019](https://doi.org/10.1109/CVPR.2019.00963)).

The Volumetric Similarity (VS, `vs`) compares only the sizes of both masks and equals 1 minus the absolute size difference divided by the sum of both sizes. It lies between 0 and 1, and two masks of equal size score 1 even when they do not overlap, so `vs` is read together with `dice`. The signed variant (`vs_signed`) lies between −2 and 2, where negative values mean that the prediction is too small and positive values that it is too large ([Taha and Hanbury 2015](https://doi.org/10.1186/s12880-015-0068-x)). The counts `v_pred`, `v_gt` and `tp` are the numbers of voxels marked in the prediction, in the reference and in both. They are not quality scores and allow per-slice results to be summed into correct per-volume values of `dice` and `vs`.

The distance metrics `hausdorff95` and `assd` as well as the tolerance of `nsd` are counted in voxels in slice mode and in millimetres in volume mode, where the voxel spacing of the file is passed to the metric. Scores of the two modes are therefore not compared with each other, as described in [Scoring Modes](Scoring-Modes). Every segmentation metric carries a short explanation in its attribute `description`, which the image quality metrics leave empty.

```python
from iqaevaluator.metrics import DICE, HAUSDORFF95

for spec in (DICE, HAUSDORFF95):
    print(f"{spec.name}: {spec.description}")
```

```text
dice: Dice similarity coefficient: overlap between predicted and ground-truth segmentation masks (1.0 = perfect overlap, 0.0 = no overlap). Domain: medical (MONAI). Scores one class per run — for a multi-label dataset, load each class in turn with Mask(label=k).
hausdorff95: 95th-percentile Hausdorff Distance: how far the predicted segmentation boundary is from the ground-truth boundary in the worst 5% of cases (lower = closer boundaries). Domain: medical (MONAI). Distance is in voxel units by default; pass `spacing=<mm-per-voxel or per-axis list>` for physical units, or the equivalent voxel size for another domain (e.g. µm for materials micrographs).
```

## Interpretation Notes

The NR metrics, the learned FR metrics `lpips` and `dists` and DreamSim were trained or tuned on natural photographs. MRI slices are gray images whose content, noise characteristics and intensity meaning differ from those photographs, so these scores serve for a relative comparison of models within one study, with the same data and the same normalization strategy, and not as absolute quality figures. The medically pretrained alternative among the perceptual metrics is `radimagenet_lpips`, and the prompts of `clip_iqa_lung` and `clip_iqa_brain` adapt only the text side of CLIP to the organ.

The runtime differs strongly between the metrics. On a central processing unit (CPU), `maniqa` is by far the slowest metric of `BUILTIN_METRICS` and needs several times as long as `ilniqe`, the second slowest, while most other metrics need only a fraction of a second per slice. A registry that omits both metrics finishes much faster. The first use of a learned metric additionally loads or downloads its weights, as listed in [Installation](Installation#model-weights).

## Backends

The pyiqa library ([IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch)) computes the image quality metrics in slice mode. The metrics `radimagenet_lpips`, `clip_iqa_lung` and `clip_iqa_brain` are plugins that the framework registers in pyiqa when the module `iqaevaluator.metrics` is imported. The [MONAI](https://monai.io) library computes `psnr` and `ssim` in volume mode as well as `dice`, `hausdorff95`, `nsd`, `assd` and `panoptic_quality`. The DreamSim package computes `dreamsim`, and the framework computes `boundary_iou`, `vs`, `vs_signed`, `v_pred`, `v_gt` and `tp` with its own functions. [Extending the Framework](Extending-the-Framework) shows how further backends are connected.
