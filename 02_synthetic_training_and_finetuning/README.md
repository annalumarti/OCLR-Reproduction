# OCLR: Reproduction and Experimental Investigation

An independent reproduction and resource-constrained experimental investigation of Object-Centric Layered Representation (OCLR) for moving object segmentation.

## Overview

This project investigates synthetic-data training, real-world fine-tuning, training-budget scaling, and cross-dataset generalization under limited computational resources.

The original OCLR architecture is retained. Additional training pipelines, dataset preparation utilities, evaluation scripts, reproducibility configurations, and visualization tools were developed to support the experimental investigation.

The final Synthetic-300 model was trained from scratch using only 300 synthetic video sequences and a cumulative budget of 20,000 optimization updates.

## Key Results

Using approximately 6.51% of the original reported synthetic training dataset size and 9.09% of the official checkpoint's training update count, the final Synthetic-300 model achieved:

- 61.68% synthetic validation modal IoU.
- 62.46% synthetic validation amodal IoU.
- 45.51% IoU on DAVIS2017-motion.
- 61.34% IoU on SegTrack v2.
- Approximately 96.13% of the locally reproduced official SegTrack performance.
- Approximately 4.53 hours of cumulative model training on a single laptop GPU.

All baseline and model comparison scores reported in this repository were measured locally.

The resource percentages describe dataset size and training update count, rather than directly measured computational efficiency.

![Resource-constrained reproduction](results/final_experiments/figure_5_resource_comparison.png)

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

This project builds upon the original implementation. The OCLR architecture and associated original research contributions belong to the original authors.

## Research Contributions

The experimental contributions of this repository include:

- Adaptation of the original OCLR implementation to a modern Windows-based GPU environment.
- Decoder-only fine-tuning using real-world visible object annotations.
- Joint heatmap and decoder fine-tuning.
- Investigation of learning-rate sensitivity during real-world fine-tuning.
- Training the complete OCLR architecture from random initialization using 300 balanced synthetic sequences.
- Progressive training-budget investigation at 3,000, 10,000, and 20,000 updates.
- Synthetic validation using 30 separate synthetic sequences.
- RAFT-based forward and backward optical flow preprocessing.
- Local reproduction of the official pretrained OCLR baseline.
- Evaluation on DAVIS2017-motion and SegTrack v2.
- Quantitative investigation of diminishing returns in synthetic-to-real generalization.
- Analysis of successful segmentation examples and failure cases.
- Resource-constrained comparison against the official pretrained model.
- Preservation of dataset manifests, training histories, experimental configurations, and figures.
- Refactoring of machine-specific paths to support reproducible research.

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

The model receives forward and backward optical flow information and predicts object-centric amodal segmentation masks and relative object ordering.

Modal segmentation masks are reconstructed from the predicted amodal masks and ordering information.

The Synthetic-300 experiments do not reduce the OCLR architecture or its parameter count.

## Experimental Environment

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
| Matplotlib | 3.11.2 |
| Pandas | 3.1.2 |
| NumPy | 2.4.6 |

The original experimental environment is recorded in `requirements-original.txt`.

The updated `requirements.txt` includes the dependencies required for the additional experimental visualization scripts.

PyTorch and torchvision are installed separately according to hardware and CUDA compatibility.

## Datasets

### DAVIS2017-motion

DAVIS2017-motion provides real-world video sequences and moving-object segmentation annotations.

For the real-world fine-tuning investigation, 30 annotated sequences were divided into:

- 20 training sequences.
- 5 validation sequences.
- 5 test sequences.

The fine-tuning validation set was held fixed across the three experiments.

The final DAVIS benchmark evaluation uses the 30 DAVIS2017-motion sequences specified by the local evaluation configuration.

Because this benchmark includes sequences used during the fine-tuning investigation, it must not be interpreted as an independent held-out benchmark for the fine-tuned models.

The main benchmark comparison instead evaluates the official pretrained model and the Synthetic-300 checkpoints, which were trained without real-world mask supervision.

### Synthetic Dataset

A balanced subset of the original OCLR synthetic dataset was used to train the complete architecture from scratch.

| Number of objects | Training sequences | Validation sequences |
|---|---:|---:|
| 1 | 100 | 10 |
| 2 | 100 | 10 |
| 3 | 100 | 10 |
| Total | 300 | 30 |

Each selected sequence contains 30 frames.

The training subset contains 9,000 video frames, while the validation subset contains 900 video frames.

The exact dataset selections are preserved in:

- `archived_runs/synthetic_train300.txt`
- `archived_runs/synthetic_val30.txt`

The same training and validation subsets were retained throughout the 3K, 10K, and 20K training stages.

Forward and backward RAFT optical flows were generated in advance and reused throughout the experiments.

### SegTrack v2

SegTrack v2 provides an additional real-world evaluation benchmark.

All 14 video sequences were included in the local evaluation.

The local SegTrack evaluation uses binary foreground segmentation, whereas DAVIS2017-motion uses multi-object segmentation.

Consequently, absolute IoU values across these datasets should not be interpreted as directly equivalent measurements.

## Experiment 1: Real-World Fine-Tuning

Three fine-tuning experiments were conducted independently, starting from the official pretrained OCLR checkpoint recorded at 220,000 iterations.

The experiments investigated whether limited real-world visible-mask supervision could improve segmentation performance.

| Experiment | Trainable components | Learning rate | Updates | Validation IoU |
|---|---|---:|---:|---:|
| Pretrained baseline | None | -- | 0 | 50.71% |
| Experiment 1 | Decoder | 2e-6 | 150 | 48.57% |
| Experiment 2 | Heatmap and decoder | 2e-6 | 500 | 47.59% |
| Experiment 3 | Heatmap and decoder | 2e-7 | 300 | 50.28% |

None of the three fine-tuning experiments exceeded the pretrained validation baseline.

At the matched 300-update comparison point, reducing the learning rate from 2e-6 to 2e-7 reduced the validation IoU decline from approximately 2.37 to 0.43 percentage points.

These results suggest sensitivity to fine-tuning under limited real-world supervision.

The individual contributions of dataset size, learning rate, frozen layers, and supervision type were not independently isolated.

The decoder-only experiment was initially configured for 600 updates but ended at update 150.

Earlier heatmap-decoder experiment settings were reconstructed from the experimental record because successive runs reused the same output filenames.

## Experiment 2: Synthetic-300 Training From Scratch

The complete OCLR architecture was initialized randomly and trained using the balanced subset of 300 synthetic video sequences.

The training budget was progressively extended from 3,000 to 10,000 and finally 20,000 updates.

The extensions resumed from the final checkpoint of the preceding training stage, including the saved model and optimizer states.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Training sequences | 300 |
| Validation sequences | 30 |
| Training budgets | 3,000 / 10,000 / 20,000 |
| Batch size | 1 |
| Initial base learning rate | 5e-5 |
| Warmup updates | 200 |
| Learning-rate decay milestones | 1,500 and 2,500 |
| Decay multiplier | 0.5 per milestone |
| Extension learning rate | 1.25e-5 |
| Optimizer | Adam |
| Random seed | 0 |
| Validation interval | 250 updates |

The training extensions restore model and optimizer states, but the original random-number generator and data-shuffling states were not saved.

Therefore, the staged experiment should not be interpreted as a bitwise-identical uninterrupted training run.

### Loss Configuration

The OCLR loss formulation was retained.

| Loss component | Weight |
|---|---:|
| Amodal binary cross-entropy | 1.0 |
| Amodal boundary loss | 0.2 |
| Modal segmentation loss | 0.1 |
| Object ordering loss | 0.05 |

### Training Runtime

| Training stage | Additional updates | Stage runtime | Cumulative runtime |
|---|---:|---:|---:|
| Initial training | 3,000 | 0.61 h | 0.61 h |
| First extension | 7,000 | 1.56 h | 2.17 h |
| Second extension | 10,000 | 2.36 h | 4.53 h |

Runtime figures are approximate and exclude dataset downloading, optical flow preprocessing, environment setup, and final benchmark evaluation.

The extended training scripts used an 85% PyTorch CUDA allocator memory-fraction limit. Evaluation of the official synthetic baseline used a 60% limit.

These limits describe PyTorch allocator configuration rather than total system GPU memory consumption.

### Synthetic Validation Results

| Training budget | Selected checkpoint | Modal IoU | Amodal IoU |
|---|---:|---:|---:|
| 3K | 2,750 | 47.55% | 57.50% |
| 10K | 9,250 | 57.29% | 62.42% |
| 20K | 18,750 | 61.68% | 62.46% |

Checkpoints were selected using the highest observed synthetic validation modal IoU within each training budget.

The reported amodal score corresponds to the same selected checkpoint.

The highest independently observed amodal IoU was 63.16% at update 18,250.

The final checkpoint at update 20,000 achieved 60.86% modal IoU and 62.10% amodal IoU.

### Learning Progression

![Synthetic validation learning curves](results/final_experiments/figure_1_validation_curves.png)

The dashed vertical lines indicate the boundaries between successive training stages.

The dotted horizontal lines indicate the official pretrained baseline measured on the same 30 synthetic validation sequences.

The selected checkpoints are marked on the modal validation curve.

The recorded initial evaluation at random initialization was approximately 8.26% modal IoU and 10.98% amodal IoU.

The combined archived training history contains 80 recorded validation checkpoints from update 250 through update 20,000.

### Training Loss

![Training loss progression](results/final_experiments/figure_2_training_loss.png)

Training loss continued to decrease throughout the extended experiments, reaching approximately 0.108 at update 20,000.

The improvements in synthetic validation performance became smaller at longer training budgets.

The decreasing training loss does not independently establish full convergence or improved performance on unseen real-world datasets.

### Archived Training Records

The complete recorded training histories are available in:

- `archived_runs/synthetic_subset_training_history.csv`
- `archived_runs/synthetic_extended_training_history.csv`
- `archived_runs/synthetic_20k_training_history.csv`
- `results/final_experiments/combined_training_history.csv`

## Experiment 3: Official Pretrained Baseline

The official flow-only OCLR checkpoint was evaluated locally to establish a common reference for the Synthetic-300 models.

The official checkpoint was also evaluated on the exact 30 synthetic validation sequences used throughout our training investigation.

The synthetic evaluation reused the same data loading, flow preparation, mask reconstruction, Hungarian matching, and IoU calculation procedures.

| Synthetic evaluation metric | Official pretrained OCLR |
|---|---:|
| Modal IoU | 85.4940% |
| Amodal IoU | 84.3597% |

The official weights were loaded using strict parameter matching.

No optimization or weight updates were performed during evaluation.

These baseline scores describe our local evaluation subset. They should not be confused with the authors' original published benchmark values.

Whether the 30 selected synthetic validation sequences were unseen during the original authors' training has not been independently established.

## Experiment 4: Real-World Generalization

The official pretrained OCLR model and the three selected Synthetic-300 checkpoints were evaluated using the local real-world evaluation pipeline.

### Complete Quantitative Results

| Model | Synthetic modal IoU | Synthetic amodal IoU | DAVIS2017-motion | SegTrack v2 |
|---|---:|---:|---:|---:|
| Official pretrained | 85.49% | 84.36% | 57.34% | 63.81% |
| Synthetic-300 (3K) | 47.55% | 57.50% | 39.95% | 56.73% |
| Synthetic-300 (10K) | 57.29% | 62.42% | 45.10% | 60.66% |
| Synthetic-300 (20K) | 61.68% | 62.46% | 45.51% | 61.34% |

All reported values are locally measured IoU percentages.

The Synthetic-300 model was not fine-tuned using real-world annotations.

![Complete model comparison](results/final_experiments/figure_3_model_comparison.png)

The final Synthetic-300 model demonstrated improvements over its original 3K checkpoint across all four reported evaluation metrics.

### Performance Improvement

| Metric | Improvement from 3K to 20K |
|---|---:|
| Synthetic modal IoU | +14.13 pp |
| Synthetic amodal IoU | +4.96 pp |
| DAVIS2017-motion | +5.56 pp |
| SegTrack v2 | +4.61 pp |

Here, pp denotes percentage points.

### Training-Budget Scaling

![Real-world generalization](results/final_experiments/figure_4_real_world_generalization.png)

| Dataset | 3K to 10K improvement | 10K to 20K improvement |
|---|---:|---:|
| DAVIS2017-motion | +5.15 pp | +0.41 pp |
| SegTrack v2 | +3.93 pp | +0.69 pp |

The results demonstrate diminishing returns in real-world segmentation performance at longer training budgets with the same restricted synthetic dataset.

Although synthetic modal validation continued improving, real-world improvements became comparatively small beyond 10,000 updates.

Additional controlled experiments would be required to isolate whether dataset diversity, optimization strategy, or domain differences are responsible for the remaining performance gap.

## Resource-Constrained Comparison

The original OCLR paper, supplementary Table 5, reports 4,608 Syn-Train sequences and 384 Syn-Val sequences ([paper](https://arxiv.org/abs/2207.02206)). Each training sequence contains 30 frames.

The downloaded official pretrained checkpoint records 220,000 training iterations.

| Resource | Original OCLR reference | Synthetic-300 |
|---|---:|---:|
| Synthetic training sequences | 4,608 | 300 |
| Synthetic training frames | 138,240 | 9,000 |
| Training update budget | 220,000 | 20,000 |
| Model parameters | 20,660,932 | 20,660,932 |

### Relative Dataset and Update Budgets

| Metric | Synthetic-300 relative to official reference |
|---|---:|
| Reported training dataset size | 6.51% |
| Training update budget | 9.09% |
| Locally reproduced DAVIS performance | 79.36% |
| Locally reproduced SegTrack performance | 96.13% |

The full 20K training budget is used for this comparison, even though the selected checkpoint was obtained at update 18,750.

The remaining performance gaps are approximately:

- DAVIS2017-motion: 11.83 percentage points.
- SegTrack v2: 2.47 percentage points.

Compared with the original 3K experiment, the final model closes approximately 32% of the original DAVIS performance gap and 65% of the original SegTrack performance gap.

The resource comparison is not a controlled computational efficiency benchmark. Differences in batch size, hardware, preprocessing, and original training settings prevent a direct comparison of total computational cost.

## Qualitative Results

The following visualization compares original RGB frames, ground-truth annotations, official pretrained OCLR predictions, and predictions from the three Synthetic-300 training budgets.

![Final DAVIS qualitative comparison](results/final_experiments/qualitative/DAVIS_final_comparison_overview.png)

### Sequence-Level Results

| Sequence | Official OCLR | 3K | 10K | 20K |
|---|---:|---:|---:|---:|
| car-shadow | 91.23% | 93.46% | 93.76% | 94.17% |
| horsejump-high | 83.74% | 84.32% | 85.56% | 86.06% |
| mbike-trick | 65.39% | 68.35% | 73.57% | 75.10% |
| car-roundabout | 71.39% | 71.24% | 70.71% | 73.56% |
| pigs | 65.56% | 21.55% | 40.13% | 39.44% |
| gold-fish | 65.10% | 14.16% | 31.48% | 33.14% |

The displayed scores represent sequence-level IoU rather than individual frame IoU.

The final model performs competitively on several selected sequences, but substantial limitations remain on more challenging multi-object scenes.

### Challenging Multi-Object Segmentation

![Gold-fish comparison](results/final_experiments/qualitative/gold-fish_final_comparison.png)

The gold-fish sequence demonstrates improvement with extended training, although instance separation remains incomplete.

![Pigs comparison](results/final_experiments/qualitative/pigs_final_comparison.png)

The pigs sequence demonstrates improved foreground recovery relative to the original 3K model. However, incorrect object assignments and instance merging remain visible.

Observed failure modes include:

- Merging independently moving objects.
- Missing individual foreground instances.
- Incomplete object boundaries.
- Fragmented segmentation.
- Reduced separation between multiple moving objects.
- Occasional false-positive foreground regions.

Mask colors represent object assignments rather than semantic categories. Color differences alone do not establish segmentation errors.

The six qualitative sequences were deliberately selected to illustrate both successful and challenging cases. They are not a statistically representative sample of the benchmark.

## Installation

Create a dedicated Python environment:

```bash
conda create -n oclr python=3.11
conda activate oclr
```

Install PyTorch and torchvision using a build compatible with your hardware and operating system.

For installation guidance:

https://pytorch.org/get-started/locally/

Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The original experimental environment is recorded in:

`requirements-original.txt`

The original CUDA-specific PyTorch versions may require a dedicated package index.

Installation and runtime compatibility on other operating systems and hardware configurations have not yet been independently verified.

## Dataset and Checkpoint Preparation

The raw datasets, optical flows, and model checkpoints are not included in this repository.

### DAVIS

Download the DAVIS2017 RGB dataset:

https://davischallenge.org/

Download the curated DAVIS2017-motion annotations provided by the OCLR authors:

https://drive.google.com/drive/folders/16zqUO1WuAp8Am4Giitc9hn2rMao6x_MA

### Synthetic Data

Download the original Syn-Train and Syn-Val datasets:

https://drive.google.com/drive/folders/1tmDq_vG_BvY5po40Ux5OBds1avUM_CbR

Use the archived dataset manifests to identify the exact selected sequences.

### SegTrack v2

Obtain the original SegTrack v2 dataset and use the included preparation script to convert it into the expected evaluation format.

### Official OCLR Checkpoint

Download the official flow-only pretrained checkpoint:

https://drive.google.com/drive/folders/1woNkxW4zf648PixXL6EyRmm5sK4gXKZ0

Expected filename:

`OCLR_flow_only_ckpt.pth`

### RAFT Checkpoint

Obtain the required pretrained RAFT weights from:

https://github.com/princeton-vl/RAFT

Default checkpoint location:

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
        SegTrackv2/
        SegTrackv2_OCLR/
            JPEGImages/
            Annotations/
            Flows_gap1/
            Flows_gap-1/
    checkpoints/
        official_pretrained/
            OCLR_flow_only_ckpt.pth
        synthetic_subset_from_scratch/
            best_modal.pth
            latest.pth
        synthetic_subset_extended/
            best_modal.pth
            latest.pth
        synthetic_subset_20k/
            best_modal.pth
            latest.pth
    archived_runs/
    new_runs/
    results/
    flow/
    models/
    data/
```

The `data` directory contains Python data-loading utilities.

The `datasets` directory contains externally downloaded datasets.

The Synthetic-300 model checkpoints are preserved separately and are not distributed with this repository.

## Configurable Paths

Directory configuration is centralized in:

`project_paths.py`

| Environment variable | Purpose |
|---|---|
| OCLR_PROJECT_ROOT | Project root |
| OCLR_DATA_ROOT | Dataset storage |
| OCLR_CHECKPOINT_DIR | Checkpoint storage |
| OCLR_RUN_DIR | New experiment logs and histories |
| OCLR_RESULTS_DIR | Evaluation and visualization results |
| OCLR_RAFT_CHECKPOINT | RAFT checkpoint location |

Windows example:

```cmd
set "OCLR_DATA_ROOT=D:\datasets\oclr"
set "OCLR_CHECKPOINT_DIR=D:\checkpoints\oclr"
```

Linux example:

```bash
export OCLR_DATA_ROOT=/path/to/datasets
export OCLR_CHECKPOINT_DIR=/path/to/checkpoints
```

Historical experimental records are stored in `archived_runs`.

Newly generated training logs and histories are directed to `new_runs` by default.

The original 3K training script retains its repository-relative checkpoint output directory. The extended training scripts use the configurable checkpoint directory.

## Reproduction Workflow

The following commands describe the intended experimental reproduction workflow using the default repository directory structure.

The original experiments completed successfully in the local Windows GPU environment.

Full end-to-end numerical reproduction using the refactored portable repository remains to be verified.

### 1. Optical Flow Preparation

The model requires forward and backward RAFT optical flows.

Generate the required synthetic subset flows:

```bash
python flow/synthetic_raft_subset.py
```

Generate additional DAVIS fine-tuning flows:

```bash
python flow/overnight_raft.py
```

The DAVIS script generates flows for the additional selected training sequences. It assumes the previously required benchmark sequences have already been processed.

Users starting from an empty dataset directory must prepare all required forward and backward optical flows before training or evaluation.

### 2. Initial Synthetic-300 Training

Train the complete OCLR architecture from random initialization:

```bash
python train_synthetic_subset.py --steps 3000 --batch_size 1 --lr 5e-5 --warmup_steps 200 --decay_steps 1500,2500 --eval_every 250
```

A single-update smoke test is available:

```bash
python train_synthetic_subset.py --smoke_test
```

### 3. Extend Training to 10K Updates

Resume from the final 3K checkpoint:

```bash
python -u train_synthetic_extended.py --resume checkpoints/synthetic_subset_from_scratch/latest.pth --steps 10000 --batch_size 1 --lr 5e-5 --warmup_steps 200 --decay_steps 1500,2500 --eval_every 250 --log_every 25
```

The effective learning rate during this extension is 1.25e-5.

The recorded best modal checkpoint was obtained at update 9,250.

### 4. Extend Training to 20K Updates

Resume from the final 10K checkpoint:

```bash
python -u train_synthetic_20k.py --resume checkpoints/synthetic_subset_extended/latest.pth --steps 20000 --batch_size 1 --lr 5e-5 --warmup_steps 200 --decay_steps 1500,2500 --eval_every 250 --log_every 25
```

The effective learning rate remains 1.25e-5.

The recorded best modal checkpoint was obtained at update 18,750.

The training scripts use separate checkpoint directories and training history filenames.

Preserve or relocate existing output files before repeating an experiment to avoid replacing previous records.

### 5. Official Synthetic Validation

Evaluate the official pretrained model using the same 30 synthetic validation sequences:

```bash
python -u evaluate_official_synthetic.py
```

This evaluation does not perform optimization or additional training.

### 6. Real-World Fine-Tuning

The fine-tuning implementations are available in:

```text
finetune_decoder.py
finetune_heatmap_decoder.py
```

Inspect the supported command-line options:

```bash
python finetune_decoder.py --help
python finetune_heatmap_decoder.py --help
```

Decoder-only fine-tuning:

```bash
python finetune_decoder.py --steps 150 --lr 2e-6 --eval_every 50 --seed 0
```

Heatmap and decoder fine-tuning:

```bash
python finetune_heatmap_decoder.py --steps 500 --lr 2e-6 --eval_every 50 --seed 0
```

Reduced-learning-rate fine-tuning:

```bash
python finetune_heatmap_decoder.py --steps 300 --lr 2e-7 --eval_every 50 --seed 0
```

The archived heatmap-decoder configuration and history correspond to the retained run files.

Earlier settings were reconstructed from the experimental record because successive experiments reused the same output filenames.

Exact numerical reproduction of those earlier runs has not yet been verified.

### 7. DAVIS2017-motion Evaluation

Official pretrained model:

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/official_pretrained/OCLR_flow_only_ckpt.pth --save_path results/visualizations/official
```

Synthetic-300 (3K):

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/synthetic_subset_from_scratch/best_modal.pth --save_path results/visualizations/synthetic300
```

Synthetic-300 (10K):

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/synthetic_subset_extended/best_modal.pth --save_path results/visualizations/synthetic300_10k
```

Synthetic-300 (20K):

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset DAVIS17m --resume_path checkpoints/synthetic_subset_20k/best_modal.pth --save_path results/visualizations/synthetic300_20k
```

### 8. SegTrack v2 Preparation and Evaluation

Prepare the dataset:

```bash
python prepare_segtrack_oclr.py
```

Generate optical flows:

```bash
python segtrack_raft.py
```

The earlier official and 3K evaluations used the included local SegTrack evaluator:

```bash
python eval_segtrack_local.py --checkpoint checkpoints/official_pretrained/OCLR_flow_only_ckpt.pth
python eval_segtrack_local.py --checkpoint checkpoints/synthetic_subset_from_scratch/best_modal.pth
```

The 10K and 20K experiments used the original evaluation entry point with corrected paths to the processed SegTrack dataset.

Synthetic-300 (10K):

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset Segtrack --resume_path checkpoints/synthetic_subset_extended/best_modal.pth --save_path results/visualizations/synthetic300_10k
```

Synthetic-300 (20K):

```bash
python eval.py --queries 3 --gaps 1,-1 --batch_size 1 --frames 30 --dataset Segtrack --resume_path checkpoints/synthetic_subset_20k/best_modal.pth --save_path results/visualizations/synthetic300_20k
```

The processed SegTrack dataset must contain RGB images, annotations, forward optical flows, and backward optical flows.

Dataset preparation should be performed on dedicated dataset copies to protect existing experimental data.

Exact numerical equivalence between the two SegTrack evaluation entry points should be checked when reproducing the experiments.

### 9. Quantitative Visualization

Generate the final quantitative figures:

```bash
python generate_final_figures.py
```

This script uses the archived training histories and recorded model comparison CSV.

The figures are exported in PNG and PDF formats.

To visualize newly reproduced training runs instead of the original archived results, update the input history paths and comparison CSV accordingly.

### 10. Qualitative Visualization

After generating the DAVIS prediction masks for all four models:

```bash
python visualize_final_comparison.py
```

The script generates six individual sequence comparisons and one combined qualitative overview.

The sequence-level scores embedded in the visualization script correspond to the recorded experiments and should be updated if different checkpoints or evaluation configurations are used.

The earlier two-model comparison remains available:

```bash
python visualize_davis_comparison.py
```

## Repository Organization

| File or directory | Description |
|---|---|
| `models/` | Original OCLR architecture |
| `data/` | Data loading and annotation utilities |
| `flow/` | RAFT implementation and preprocessing |
| `dino/` | Original test-time adaptation implementation |
| `archived_runs/` | Recorded configurations, histories, logs, and manifests |
| `results/comparison_figures/` | Original qualitative comparisons |
| `results/final_experiments/` | Final quantitative and qualitative results |
| `project_paths.py` | Centralized directory configuration |
| `config.py` | Dataset and evaluation configuration |
| `train_synthetic_subset.py` | Initial 3K training |
| `train_synthetic_extended.py` | Training extension to 10K updates |
| `train_synthetic_20k.py` | Training extension to 20K updates |
| `evaluate_official_synthetic.py` | Official synthetic baseline evaluation |
| `finetune_decoder.py` | Decoder-only fine-tuning |
| `finetune_heatmap_decoder.py` | Heatmap and decoder fine-tuning |
| `prepare_segtrack_oclr.py` | SegTrack dataset preparation |
| `segtrack_raft.py` | SegTrack optical flow preprocessing |
| `eval_segtrack_local.py` | Local SegTrack evaluation |
| `generate_final_figures.py` | Quantitative visualization |
| `visualize_final_comparison.py` | Four-model qualitative comparison |
| `visualize_davis_comparison.py` | Original qualitative comparison |
| `requirements.txt` | Updated installation dependencies |
| `requirements-original.txt` | Original recorded experimental environment |
| `README-original.md` | Original OCLR documentation |
| `LICENSE` | Original repository license |

## Final Experimental Artifacts

The final recorded numerical results are available in:

[Model comparison CSV](results/final_experiments/model_comparison.csv)

[Combined training history CSV](results/final_experiments/combined_training_history.csv)

### Quantitative Figures

1. [Synthetic validation learning curves](results/final_experiments/figure_1_validation_curves.pdf)
2. [Training loss progression](results/final_experiments/figure_2_training_loss.pdf)
3. [Complete model performance comparison](results/final_experiments/figure_3_model_comparison.pdf)
4. [Real-world generalization](results/final_experiments/figure_4_real_world_generalization.pdf)
5. [Resource-constrained comparison](results/final_experiments/figure_5_resource_comparison.pdf)

### Qualitative Figures

The complete qualitative comparison collection is available in:

[Final qualitative comparisons](results/final_experiments/qualitative/)

## Experimental Limitations

The following limitations should be considered when interpreting the results:

- Synthetic training was restricted to 300 sequences.
- Training was limited to a cumulative budget of 20,000 updates.
- The synthetic training experiments represent successive stages of one training trajectory rather than independent repeated trials.
- Random-number generator and data-shuffling states were not restored during training extensions.
- Only one training seed was investigated.
- Statistical significance and run-to-run variability were not established.
- The official model's original training conditions were not reproduced in full.
- The original training dataset size is approximate.
- Training update counts do not directly measure total computational cost.
- The official model's exposure to the selected synthetic validation sequences has not been independently verified.
- Real-world fine-tuning used only 20 training sequences.
- Fine-tuning used visible-mask supervision rather than complete real-world amodal annotations.
- Real-world amodal segmentation performance could not be directly evaluated.
- The effects of dataset size, learning rate, frozen layers, and supervision type were not independently isolated.
- DAVIS and SegTrack use different local evaluation configurations.
- Exact numerical equivalence between the SegTrack evaluation entry points has not been independently established.
- Qualitative examples were selected for illustrative purposes.
- Archived fine-tuning run files do not preserve every earlier experiment as a separate configuration and history.
- Cross-platform compatibility and full reproduction of the refactored repository remain to be verified.

## Conclusions

This investigation demonstrates that the original OCLR architecture can learn meaningful object-centric segmentation representations from a substantially restricted synthetic dataset.

Increasing the training budget from 3,000 to 20,000 updates improved synthetic modal validation IoU by 14.13 percentage points, DAVIS2017-motion performance by 5.56 percentage points, and SegTrack performance by 4.61 percentage points.

The final model achieved approximately 96.13% of the locally reproduced official SegTrack performance using approximately 6.51% of the original reported synthetic training dataset size and 9.09% of the official checkpoint's training updates.

However, a substantial performance gap remains on DAVIS2017-motion and synthetic validation.

The experiments also reveal diminishing returns in real-world performance beyond 10,000 training updates and persistent difficulties in challenging multi-object scenes.

The real-world fine-tuning investigations demonstrate that adapting a pretrained model using limited visible-mask supervision does not necessarily improve segmentation accuracy.

Together, these findings highlight the importance of synthetic training diversity, optimization strategy, supervision quality, domain generalization, and object separation in moving-object segmentation.

## Reproducibility and Research Integrity

This repository preserves recorded experimental configurations, dataset selections, training histories, numerical results, and qualitative comparisons.

Machine-specific personal paths have been removed from the repository's portable scripts and archived log copies where applicable.

The original experimental records and model checkpoints are preserved separately.

The reported numerical results were obtained from completed experiments rather than estimated or simulated values.

The portable repository is intended to support reproducibility, but exact numerical reproduction has not yet been independently verified.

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

External datasets, dataset-derived imagery, and pretrained model weights remain subject to their respective licenses and distribution terms.

The repository should remain private until relevant redistribution permissions have been verified.

## Dataset Attribution

The qualitative comparisons contain selected DAVIS2017 video frames, DAVIS2017-motion annotations curated by the OCLR authors, and locally generated segmentation predictions.

- DAVIS dataset: https://davischallenge.org/
- DAVIS 2017 paper: https://arxiv.org/abs/1704.00675
- DAVIS dataset license: https://creativecommons.org/licenses/by-nc/4.0/
- OCLR research and curated annotations: https://github.com/jyxarthur/oclr_model
- SegTrack v2: used for research evaluation.

The qualitative figures were assembled for academic research and educational purposes. Original imagery and annotations remain subject to their respective rights and distribution terms. The software license does not override dataset licensing restrictions.


## Reproducibility Verification

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for compatibility improvements, verification scripts, CPU and GPU inference results, and remaining limitations.
