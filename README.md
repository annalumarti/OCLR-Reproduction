# OCLR: Reproduction and Experimental Investigation

## Overview

This repository presents an independent reproduction and experimental investigation of Object-Centric Layered Representation (OCLR) for moving object segmentation, originally introduced at NeurIPS 2022.

The objective of this project is to investigate the effectiveness of synthetic-data training, real-world fine-tuning, and cross-dataset generalization under limited computational resources.

The original OCLR architecture is retained, while additional training pipelines, dataset preparation utilities, evaluation scripts, reproducibility configurations, and qualitative visualization tools are developed to support the experimental investigation.

## Original Research

**Segmenting Moving Objects via an Object-Centric Layered Representation**

Junyu Xie, Weidi Xie, Andrew Zisserman

Visual Geometry Group, University of Oxford

NeurIPS 2022

- [Original Repository](https://github.com/jyxarthur/oclr_model)
- [Research Paper](https://arxiv.org/abs/2207.02206)
- [Project Page](https://www.robots.ox.ac.uk/~vgg/research/oclr/)
- [Original Documentation](README-original.md)

Upstream Git commit:

`11acab7f97a9f5c2059127e22d3a2134611b6393`

This project builds upon the original implementation. The OCLR architecture and associated research contributions belong to the original authors.

## Research Contributions

The experimental contributions of this repository include:

- Adaptation of the original OCLR implementation to a modern Windows-based GPU environment.
- Implementation of decoder-only fine-tuning using real-world visible object annotations.
- Implementation of joint heatmap and decoder fine-tuning.
- Investigation of learning-rate sensitivity during real-world fine-tuning.
- Training the complete OCLR architecture from scratch using a balanced subset of 300 synthetic video sequences.
- Independent validation using 30 synthetic video sequences.
- RAFT-based forward and backward optical flow preprocessing.
- Evaluation on DAVIS2017-motion and SegTrack v2.
- Quantitative and qualitative comparison against the official pretrained model.
- Analysis of segmentation failures and synthetic-to-real generalization.
- Preservation of experimental configurations, training histories, and dataset manifests.
- Refactoring of machine-specific directory paths to support reproducible research.

## Model Architecture

The original OCLR architecture is retained throughout the experiments.

| Parameter | Configuration |
|---|---|
| Model parameters | 20,660,932 |
| Input resolution | 128 x 224 |
| Temporal sequence length | 30 frames |
| Object queries | 3 |
| Input flow channels | 4 |
| Optical flow gaps | +1 and -1 |
| Optical flow estimator | RAFT |

The model receives forward and backward optical flow information and predicts object-centric amodal masks and relative object ordering.

Modal segmentation masks are reconstructed from the predicted amodal masks and ordering information.

## Experimental Environment

The experiments were conducted using the following environment:

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| GPU memory | Approximately 8 GB |
| Python | 3.11 |
| PyTorch | 2.14.1+cu132 |
| Torchvision | 0.29.1+cu132 |
| CUDA build | 13.2 |
| Environment manager | Anaconda |

The exact Python package versions used during experimentation are preserved in `requirements-original.txt`.

## Datasets

### DAVIS2017-motion

DAVIS2017-motion provides real-world video sequences and moving-object segmentation annotations.

For the real-world fine-tuning investigation, 30 annotated sequences were divided into:

- 20 training sequences
- 5 validation sequences
- 5 test sequences

The fine-tuning validation set was held fixed across the three experiments.

The final benchmark evaluation uses the 30 DAVIS2017-motion sequences specified by the evaluation configuration.

Because this benchmark includes sequences used during the fine-tuning investigation, it must not be interpreted as an independent held-out evaluation of the fine-tuned models.

The final benchmark comparison reported below instead evaluates the official pretrained model and the independently trained Synthetic-300 model.

### Synthetic Dataset

A balanced subset of the original OCLR synthetic dataset was used to train the complete architecture from scratch.

| Number of objects | Training sequences | Validation sequences |
|---|---:|---:|
| 1 | 100 | 10 |
| 2 | 100 | 10 |
| 3 | 100 | 10 |
| Total | 300 | 30 |

The exact dataset selections are preserved in:

- `archived_runs/synthetic_train300.txt`
- `archived_runs/synthetic_val30.txt`

Each selected sequence contains 30 frames.

### SegTrack v2

SegTrack v2 provides an additional real-world evaluation benchmark.

All 14 video sequences were included in the local evaluation.

The local SegTrack evaluation uses binary foreground segmentation, whereas DAVIS2017-motion uses multi-object segmentation. Consequently, absolute IoU values across these datasets should not be interpreted as directly equivalent measurements.

## Experiment 1: Real-World Fine-Tuning

Three fine-tuning experiments were conducted independently, starting from the official pretrained OCLR checkpoint at 220,000 iterations.

The experiments investigated whether limited real-world visible-mask supervision could improve segmentation performance.

| Experiment | Trainable components | Learning rate | Updates | Validation IoU |
|---|---|---:|---:|---:|
| Pretrained baseline | None | -- | 0 | 50.71% |
| Experiment 1 | Decoder | 2e-6 | 150 | 48.57% |
| Experiment 2 | Heatmap and decoder | 2e-6 | 500 | 47.59% |
| Experiment 3 | Heatmap and decoder | 2e-7 | 300 | 50.28% |

None of the three fine-tuning experiments exceeded the pretrained validation baseline.

At the matched 300-update comparison point, reducing the learning rate from 2e-6 to 2e-7 reduced the validation IoU decline from approximately 2.37 to 0.43 percentage points.

These results suggest that the pretrained representation is sensitive to fine-tuning under limited real-world supervision.

The individual contributions of dataset size, learning rate, frozen layers, and supervision type were not independently isolated.

## Experiment 2: Synthetic-300 Training From Scratch

The complete OCLR architecture was trained from random initialization using the balanced subset of 300 synthetic video sequences.

### Training Configuration

| Parameter | Value |
|---|---|
| Training sequences | 300 |
| Validation sequences | 30 |
| Training updates | 3,000 |
| Batch size | 1 |
| Initial base learning rate | 5e-5 |
| Warmup updates | 200 |
| Learning-rate decay milestones | 1,500 and 2,500 |
| Optimizer | Adam |
| Random seed | 0 |
| Validation interval | 250 updates |
| Training runtime | Approximately 0.61 hours |

### Loss Configuration

The original OCLR loss formulation was retained.

| Loss component | Weight |
|---|---:|
| Amodal binary cross-entropy | 1.0 |
| Amodal boundary loss | 0.2 |
| Modal segmentation loss | 0.1 |
| Object ordering loss | 0.05 |

### Synthetic Validation Results

| Training update | Modal IoU | Amodal IoU |
|---|---:|---:|
| 0 | 8.26% | 10.98% |
| 250 | 35.99% | 20.96% |
| 500 | 39.06% | 30.26% |
| 750 | 39.55% | 35.12% |
| 1,000 | 40.85% | 43.67% |
| 1,250 | 39.36% | 47.13% |
| 1,500 | 42.70% | 50.01% |
| 1,750 | 45.36% | 53.02% |
| 2,000 | 45.07% | 53.68% |
| 2,250 | 46.56% | 56.05% |
| 2,500 | 45.76% | 54.19% |
| 2,750 | 47.55% | 57.50% |
| 3,000 | 46.41% | 56.57% |

The best observed checkpoint was obtained at update 2,750.

The model demonstrated substantial learning relative to random initialization. However, the limited training budget does not establish full convergence.

The complete recorded training history is available in:

`archived_runs/synthetic_subset_training_history.csv`

## Experiment 3: Real-World Generalization

The official pretrained OCLR model and the independently trained Synthetic-300 model were evaluated on two real-world datasets.

### Quantitative Results

| Dataset | Official pretrained OCLR | Synthetic-300 | Difference |
|---|---:|---:|---:|
| DAVIS2017-motion | 57.34% | 39.95% | -17.39 pp |
| SegTrack v2 | 63.81% | 56.73% | -7.08 pp |

All reported values represent local experimental IoU measurements.

The Synthetic-300 model retains measurable real-world segmentation capability despite being trained from scratch on a substantially restricted synthetic dataset.

The performance gap relative to the official pretrained model is larger on DAVIS2017-motion than on the local binary foreground SegTrack evaluation.

These results demonstrate synthetic-to-real transfer, but do not establish that the reduced synthetic dataset is sufficient to reproduce the performance of the fully pretrained model.

## Qualitative Results

The following visualization compares original RGB frames, ground-truth annotations, official OCLR predictions, and Synthetic-300 predictions.

![DAVIS qualitative comparison](results/comparison_figures/DAVIS_comparison_overview.png)

### Sequence-Level Results

| Sequence | Official OCLR | Synthetic-300 |
|---|---:|---:|
| car-shadow | 91.23% | 93.46% |
| horsejump-high | 83.74% | 84.32% |
| mbike-trick | 65.39% | 68.35% |
| car-roundabout | 71.39% | 71.24% |
| pigs | 65.56% | 21.55% |
| gold-fish | 65.10% | 14.16% |

The individual comparison figures are available in:

`results/comparison_figures/`

The displayed scores represent sequence-level IoU rather than individual frame IoU.

The Synthetic-300 model performs competitively on several selected sequences but exhibits substantial failures on more challenging multi-object scenes.

Observed failure modes include:

- Merging independently moving objects.
- Missing individual foreground instances.
- Incomplete object boundaries.
- Reduced separation between multiple moving objects.

These examples illustrate both successful generalization and important limitations of the restricted training configuration.

## Installation

Create a dedicated Python environment:

```bash
conda create -n oclr python=3.11
conda activate oclr
```

Install PyTorch and Torchvision using a build compatible with your hardware and operating system.

For installation guidance, refer to:

https://pytorch.org/get-started/locally/

Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The exact original experimental environment is recorded in:

`requirements-original.txt`

The original CUDA-specific package versions may require a dedicated PyTorch package index.

Installation and runtime compatibility on operating systems and hardware configurations other than the original experimental environment have not yet been independently verified.

## Dataset and Checkpoint Preparation

The datasets and pretrained model weights are not included in this repository.

### DAVIS

Download the DAVIS2017 RGB dataset from the official DAVIS project:

https://davischallenge.org/

Download the curated DAVIS2017-motion annotations provided by the OCLR authors:

https://drive.google.com/drive/folders/16zqUO1WuAp8Am4Giitc9hn2rMao6x_MA

### Synthetic Data

Download the original Syn-Train and Syn-Val datasets:

https://drive.google.com/drive/folders/1tmDq_vG_BvY5po40Ux5OBds1avUM_CbR

### SegTrack v2

Obtain the original SegTrack v2 dataset and use the included preparation script to convert it into the expected local evaluation format.

### Official OCLR Checkpoint

Download the official flow-only pretrained checkpoint from:

https://drive.google.com/drive/folders/1woNkxW4zf648PixXL6EyRmm5sK4gXKZ0

The expected checkpoint filename is:

`OCLR_flow_only_ckpt.pth`

### RAFT Checkpoint

Obtain the required pretrained RAFT weights from the original RAFT project:

https://github.com/princeton-vl/RAFT

The default expected checkpoint location is:

`flow/raft-things.pth`

### Expected Directory Structure

```text
repository/
    datasets/
        DAVIS2017/
            DAVIS/
                JPEGImages/
                    480p/
        DAVIS17motion/
            Annotations/
                480p/
        Flows_gap1/
        Flows_gap-1/
        Synthetic/
            Syn-train/
                JPEGImages/
                AmodalAnnotations/
                Flows_gap1/
                Flows_gap-1/
            Syn-val/
                JPEGImages/
                AmodalAnnotations/
                Flows_gap1/
                Flows_gap-1/
        SegTrackv2_OCLR/
    checkpoints/
        official_pretrained/
            OCLR_flow_only_ckpt.pth
        synthetic_subset_from_scratch/
            best_modal.pth
    archived_runs/
    new_runs/
    results/
    flow/
    models/
    data/
```

The `data` directory contains Python data-loading utilities, whereas `datasets` contains externally downloaded datasets.

The Synthetic-300 checkpoint is not currently distributed with this repository. It can be regenerated using the included training script and exact dataset manifests.

## Configurable Paths

Directory configuration is centralized in:

`project_paths.py`

The following environment variables allow users to override the default locations:

| Environment variable | Purpose |
|---|---|
| OCLR_PROJECT_ROOT | Project root |
| OCLR_DATA_ROOT | Dataset storage |
| OCLR_CHECKPOINT_DIR | Input checkpoint storage |
| OCLR_RUN_DIR | Experiment logs and histories |
| OCLR_RESULTS_DIR | Evaluation results |
| OCLR_RAFT_CHECKPOINT | RAFT checkpoint location |

For example, on Windows:

```cmd
set "OCLR_DATA_ROOT=D:\datasets\oclr"
set "OCLR_CHECKPOINT_DIR=D:\checkpoints\oclr"
```

On Linux:

```bash
export OCLR_DATA_ROOT=/path/to/datasets
export OCLR_CHECKPOINT_DIR=/path/to/checkpoints
```

By default, historical experimental records are stored in `archived_runs`, while newly generated training logs and histories are directed to `new_runs`.

## Reproduction Workflow

The following commands describe the intended experimental workflow.

The portability refactoring has passed Python syntax checks. Full end-to-end reproduction using the refactored repository remains to be verified.

### 1. Optical Flow Preparation

The model requires forward and backward RAFT optical flows.

The original RAFT utilities are provided in the `flow` directory.

Generate the required synthetic subset flows:

```bash
python flow/synthetic_raft_subset.py
```

Generate the additional DAVIS fine-tuning flows:

```bash
python flow/overnight_raft.py
```

The DAVIS script generates flows for the additional selected training sequences. It assumes the previously required benchmark sequences have already been processed.

Users reproducing the experiments from an empty dataset directory must prepare all required forward and backward flows before training or evaluation.

### 2. Synthetic-300 Training

Train the full OCLR model from scratch:

```bash
python train_synthetic_subset.py --steps 3000 --batch_size 1 --lr 5e-5 --warmup_steps 200 --decay_steps 1500,2500 --eval_every 250
```

A single-update smoke test is also available:

```bash
python train_synthetic_subset.py --smoke_test
```

Training and optical flow generation can require substantial GPU resources and disk storage.

### 3. Real-World Fine-Tuning

The fine-tuning implementations are available in:

```text
finetune_decoder.py
finetune_heatmap_decoder.py
```

The original recorded configurations are available in `archived_runs`.

Inspect the supported command-line options before running:

```bash
python finetune_decoder.py --help
python finetune_heatmap_decoder.py --help
```

Use the training configurations described in the experimental results section to reproduce the three investigations.

The archived heatmap-decoder configuration and history correspond to the retained run files. Earlier configurations and numerical results are summarized in this README because successive experiments reused the same output filenames.

### 4. DAVIS2017-motion Evaluation

Evaluate the official pretrained model:

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/official_pretrained/OCLR_flow_only_ckpt.pth --save_path results/visualizations/official
```

Evaluate the Synthetic-300 model:

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/synthetic_subset_from_scratch/best_modal.pth --save_path results/visualizations/synthetic300
```

The example commands assume checkpoints are stored in the default repository directory structure.

### 5. SegTrack v2 Preparation and Evaluation

Prepare the dataset:

```bash
python prepare_segtrack_oclr.py
```

Generate optical flows:

```bash
python segtrack_raft.py
```

Evaluate the official pretrained checkpoint:

```bash
python eval_segtrack_local.py --checkpoint checkpoints/official_pretrained/OCLR_flow_only_ckpt.pth
```

Evaluate the Synthetic-300 checkpoint:

```bash
python eval_segtrack_local.py --checkpoint checkpoints/synthetic_subset_from_scratch/best_modal.pth
```

Dataset preparation and preprocessing should be performed on dedicated dataset copies to protect existing experimental data.

### 6. Qualitative Visualization

After generating the DAVIS prediction masks for both models:

```bash
python visualize_davis_comparison.py
```

The visualization script generates individual sequence comparisons and a combined overview.

The numerical labels correspond to the recorded experimental results and should be updated if different checkpoints or evaluation configurations are used.

## Repository Organization

```text
models/
    Original OCLR model architecture

data/
    Data loading and annotation utilities

flow/
    RAFT implementation and preprocessing scripts

dino/
    Original test-time adaptation implementation

archived_runs/
    Recorded configurations, histories, logs,
    and exact synthetic dataset manifests

results/comparison_figures/
    Recorded qualitative comparison figures

project_paths.py
    Centralized directory configuration

config.py
    OCLR dataset and evaluation configuration

train_synthetic_subset.py
    Synthetic-300 training implementation

finetune_decoder.py
    Decoder-only real-world fine-tuning

finetune_heatmap_decoder.py
    Heatmap and decoder fine-tuning

prepare_segtrack_oclr.py
    SegTrack dataset preparation

segtrack_raft.py
    SegTrack optical flow generation

eval_segtrack_local.py
    Local SegTrack evaluation

visualize_davis_comparison.py
    Qualitative segmentation comparison

requirements.txt
    Installation dependencies excluding PyTorch

requirements-original.txt
    Recorded experimental environment

README-original.md
    Original OCLR documentation

LICENSE
    Original repository license
```

## Experimental Limitations

The following limitations should be considered when interpreting the results:

- Synthetic training was restricted to 300 sequences.
- Training was limited to 3,000 optimization updates.
- Real-world fine-tuning used only 20 training sequences.
- Fine-tuning used visible-mask supervision rather than complete real-world amodal annotations.
- Real-world amodal segmentation performance could not be directly evaluated.
- The official pretrained checkpoint received substantially more training than the Synthetic-300 model.
- The effects of dataset size, learning rate, frozen layers, and supervision type were not independently isolated.
- DAVIS and SegTrack use different local evaluation configurations.
- Cross-platform compatibility and full reproduction of the refactored repository remain to be verified.
- Archived fine-tuning run files do not preserve every earlier experiment as a separate configuration and history.

## Conclusions

This investigation demonstrates that the original OCLR architecture can learn meaningful object-centric segmentation representations from a substantially restricted synthetic dataset.

The independently trained Synthetic-300 model improves considerably over random initialization and achieves measurable generalization on two real-world video segmentation benchmarks.

However, the official pretrained model retains stronger overall performance, particularly on challenging multi-object scenes.

The real-world fine-tuning experiments also demonstrate that adapting a pretrained model using limited visible-mask supervision does not necessarily improve segmentation accuracy.

These findings highlight the importance of synthetic training diversity, optimization strategy, supervision quality, and object separation in moving-object segmentation.

## Reproducibility and Research Integrity

This repository preserves the recorded experimental configurations, dataset selections, numerical results, and qualitative comparisons.

Machine-specific personal directory paths have been removed from the public copies of experimental logs. Numerical results and training settings are retained.

The original experimental records and model checkpoints are preserved separately.

The reported numerical results were obtained from completed experiments, not estimated or simulated values.

## Acknowledgments

This project builds upon the original OCLR implementation by Junyu Xie, Weidi Xie, and Andrew Zisserman.

Additional acknowledgment is given to the developers of RAFT, DINO, DAVIS, SegTrack v2, and the associated open-source research tools.

## Citation

Please cite the original OCLR research when using the architecture or associated methodology:

```bibtex
@inproceedings{xie2022segmenting,
    title = {Segmenting Moving Objects via an Object-Centric Layered Representation},
    author = {Junyu Xie and Weidi Xie and Andrew Zisserman},
    booktitle = {Advances in Neural Information Processing Systems},
    year = {2022}
}
```

## License

The original OCLR repository license and retained third-party license files are included in this repository.

External datasets and pretrained model weights remain subject to their respective licenses and distribution terms.

## Fine-Tuning Reproduction Commands

Decoder-only fine-tuning was originally configured for 600 updates, but the recorded experiment ended at update 150. The following command targets the recorded endpoint.

    python finetune_decoder.py --steps 150 --lr 2e-6 --eval_every 50 --seed 0

Heatmap and decoder fine-tuning:

    python finetune_heatmap_decoder.py --steps 500 --lr 2e-6 --eval_every 50 --seed 0

Reduced-learning-rate fine-tuning:

    python finetune_heatmap_decoder.py --steps 300 --lr 2e-7 --eval_every 50 --seed 0

The earlier heatmap-decoder run settings are reconstructed from the experimental record because its configuration file was overwritten by the subsequent run. Exact numerical reproduction has not yet been verified.
