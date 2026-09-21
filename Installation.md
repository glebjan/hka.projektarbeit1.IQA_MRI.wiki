# Installation

## Requirements

The framework requires Python 3.12 or newer, as declared by `requires-python = ">=3.12"` in `pyproject.toml`, and is developed on Python 3.14. The environment manager Hatch and the package installer uv must be available on the `PATH`, and git is needed to obtain the source code. Network access is required on the first use of every metric that loads pretrained weights. The pyiqa backend and the Contrastive Language-Image Pre-training (CLIP) backbone RN50 of the CLIP-based metrics download their weights into the torch hub cache of the user (by default `~/.cache/torch/hub`), and DreamSim downloads about one gigabyte of weights into `models/dreamsim`.

## Obtaining the Source Code

The repository is cloned with git, and all further commands run in its root directory.

<!-- example: norun -->
```bash
git clone https://github.com/glebjan/hka.projektarbeit1.IQA_MRI.git
cd hka.projektarbeit1.IQA_MRI
```

## Environments

Hatch manages two separate environments, one for running evaluations and one for development and calibration. Both use uv as installer. A third, auxiliary environment `types` only runs the type checker mypy through `hatch run types:check`. The following table lists the two environments with their location, content and creation command.

| Environment | Path | Content | Creation |
|---|---|---|---|
| `default` | `.venv/` | Runtime installation of the package without own development tools | `hatch env create` |
| `calibration` | `.venv-calibration/` | Runtime installation plus the extra `calibration` (MedPy 0.5.2, surface-distance 0.1, panopticapi at commit 7bb4655) and pytest, ruff, pre-commit and yapf | `hatch env create calibration` |

The runtime environment is created with the following command. The environment `calibration` serves development, the test suite and the comparison against reference implementations, which [Testing and Calibration](Testing-and-Calibration) describes.

<!-- example: norun -->
```bash
hatch env create
```

Without Hatch, uv alone creates an equivalent runtime environment in `.venv` and installs the package in editable mode.

<!-- example: norun -->
```bash
uv venv .venv && uv pip install -e .
```

All runtime dependencies in `pyproject.toml` are pinned to exact versions, for example `torch==2.14.0` and `pyiqa==0.1.15.post2`. The pins serve reproducibility, because updates of the metric backends can shift the scores of otherwise identical runs. The pin `setuptools==80.10.2` must stay below version 81, because the package `openai-clip` imports the module `pkg_resources`, which setuptools 81 removes.

## Model Weights

Several learning-based metrics depend on pretrained weights, which are obtained in different ways. The following table lists where each set of weights comes from.

| Weights | Used by | Location | Origin |
|---|---|---|---|
| RadImageNet ResNet50 | `radimagenet_lpips` | `models/RadImageNet_pytorch/ResNet50.pt` | Part of the repository (about 90 MB, tracked in git) |
| DreamSim | `dreamsim` | `models/dreamsim` | Downloaded on first use (about 1 GB, ignored by git) |
| CLIP RN50 | `clipiqa`, `clip_iqa_lung`, `clip_iqa_brain` | Torch hub cache of the user | Downloaded on first use |
| pyiqa model weights | pyiqa metrics such as `lpips`, `dists`, `musiq`, `maniqa` | Torch hub cache of the user | Downloaded on first use |

## Working Directory

All relative paths in `iqaevaluator/constants.py` resolve against the current working directory. These are `RESNET50` (`models/RadImageNet_pytorch/ResNet50.pt`), `DREAMSIM_CACHE` (`models/dreamsim`) and `REPORT` (`report/IXI661_report.csv`), so every command runs from the repository root. The function `evaluate()` is defined in the reference script `src/main.py`, which is not part of the installed package. For `from main import evaluate` to work, the directory `src` is added to `PYTHONPATH`. All examples in this wiki assume the following preparation in the repository root.

<!-- example: norun -->
```bash
source .venv/bin/activate
export PYTHONPATH=src
```

## Device

The constant `DEVICE` is `cuda` when PyTorch detects a device for the Compute Unified Device Architecture (CUDA) and `cpu` otherwise. It is resolved once at import time and shared by all metric adapters. Only the DreamSim builder `dreamsim_spec()` accepts its own `device` argument, for example `"mps"` for Metal Performance Shaders (MPS) on Apple silicon.

The following check confirms that the package imports correctly and prints the number of metric specifications in `BUILTIN_METRICS` and `SEGMENTATION_METRICS` together with the selected device.

```python
from iqaevaluator.metrics import BUILTIN_METRICS, SEGMENTATION_METRICS, DEVICE
print(len(BUILTIN_METRICS), len(SEGMENTATION_METRICS), DEVICE)
```

```text
18 11 cpu
```

The output above stems from a machine without a CUDA device, and the device shown differs between machines.
