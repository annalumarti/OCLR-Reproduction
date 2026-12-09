# Study 1: Real-Data Training

## Overview

This folder contains our OCLR real-data experiments, including training from scratch with different dataset sizes, synthetic-to-real fine-tuning, and evaluation against the official synthetic-pretrained model.

## Experiments

- **Real5:** 5 training videos, 500 updates (initial pilot).
- **Real20:** 20 training videos, 2,000 updates.
- **Real50:** 50 training videos, up to 20,000 updates. Best checkpoint selected at update 12,500.
- **Synthetic-to-real fine-tuning:** Fine-tunes the official synthetic checkpoint on real videos for 500 updates.

## Folder Structure

    01_real_data_training/
    ├── README.md
    ├── notebook/
    │   ├── Real5_Training.ipynb
    │   ├── Real20_Training.ipynb
    │   ├── Real50_Training.ipynb
    │   ├── Synthetic_Real_Finetuning.ipynb
    │   ├── Expanded_Baseline_Evaluation.ipynb
    │   ├── 24_Video_Validation_Comparison.ipynb
    │   ├── Earlier_5_Video_Final_Evaluation.ipynb
    │   └── Final_10_Video_Test.ipynb
    └── results/
        ├── training_histories/
        ├── validation_results/
        ├── test_results/
        ├── training_curves/
        └── prediction_examples/

## Setup

The notebooks run in **Google Colab** and use this Google Drive directory:

    /content/drive/MyDrive/DeepLearning_FinalProject/

1. Open a notebook in Colab and select a GPU runtime for training.
2. Run the Google Drive mount/setup cells and authorize access.
3. Make sure the project folder is at the path above. If not, update the project path in the notebook.
4. Run the notebook from the beginning to complete the required setup and data preparation.

The notebooks use DAVIS 2017 Unsupervised frames and DAVIS17-motion visible-object masks. They prepare the data and generate/cache RAFT optical flow as needed.

## Google Drive Structure

The notebooks expect the following folders and checkpoints:

    DeepLearning_FinalProject/
    ├── real_training/                         # Real5 checkpoints
    ├── real20_scratch_2000_v1/                # Real20 checkpoints and history
    ├── real50_scratch_20000_v1/               # Real50 checkpoints and history
    ├── real20_finetune_500_lr1e-5_v1/         # Fine-tuned checkpoint and history
    ├── pretrained/
    │   └── OCLR_flow_only_ckpt.pth             # Official synthetic checkpoint
    ├── expanded_baseline_v1/
    ├── comparison_24_validation_v1/
    ├── final_test_v1/
    └── final10_frozen_v1/

**Important checkpoint dependencies:**
- Real5 checkpoint: expanded baseline and earlier five-video evaluation.
- Real20 and Real50 best checkpoints: 24-video validation and final ten-video test.
- Official synthetic checkpoint: fine-tuning and model comparisons.
- Fine-tuned checkpoint: earlier five-video evaluation.

Training notebooks create checkpoints, while evaluation notebooks load existing ones.

## Notebook Guide

| Notebook | Purpose |
|---|---|
| `Real5_Training.ipynb` | Initial five-video training experiment. |
| `Real20_Training.ipynb` | Trains OCLR from scratch on 20 videos. |
| `Real50_Training.ipynb` | Trains OCLR from scratch on 50 videos. |
| `Synthetic_Real_Finetuning.ipynb` | Fine-tunes the official synthetic-pretrained model on real data. |
| `Expanded_Baseline_Evaluation.ipynb` | Evaluates the earlier Real5, Real20, and synthetic baselines. |
| `24_Video_Validation_Comparison.ipynb` | Compares Real20, Real50, and synthetic checkpoints on 24 validation videos. |
| `Earlier_5_Video_Final_Evaluation.ipynb` | Earlier four-model comparison on five reserved test videos. |
| `Final_10_Video_Test.ipynb` | Final comparison on ten reserved test videos. |

**Recommended sequence:** Real20 training → Real50 training → 24-video validation comparison → final ten-video test.

Real5 is the initial pilot. Fine-tuning and the earlier five-video evaluation are separate experiments.

## Results

Mean visible-mask IoU:

| Model | 24-video Validation | 10-video Test |
|---|---:|---:|
| Real20 | 38.46% | 40.49% |
| Real50 | 55.09% | 51.99% |
| Official Synthetic | 60.08% | 54.58% |

On the ten-video test, Real50 improved by **11.50 percentage points** over Real20 and was **2.59 points** below the official synthetic model.

*Note: These results measure visible-mask IoU, not the full original paper benchmark.*

## Results Files

The `results/` folder is intended for exported training histories, CSV/JSON comparison reports, plots, and selected prediction examples.

These files can be copied from the corresponding Google Drive run folders so the experiments can be reviewed without rerunning them.

Large datasets, optical-flow caches, and model checkpoints are not stored in this GitHub folder.
