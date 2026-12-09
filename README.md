# Refining Video Segmentation Models for Real-World Applications

ECE4990.01 | Ryan Lui, Annalucia Martinez, Muhammad Haiman Azwan

This academic project investigates training strategies, resource-constrained synthetic learning, and architectural simplification for moving-object segmentation using the flow-only Object-Centric Layered Representation (OCLR) model.

## Experimental studies

| Study | Investigation | Implementation and instructions |
|---|---|---|
| 1 | Real-data training and adaptation | [Real-data training](01_real_data_training/README.md) |
| 2 | Reduced-budget synthetic training and real-data fine-tuning | [Synthetic training and fine-tuning](02_synthetic_training_and_finetuning/README.md) |
| 3 | Framewise foreground CNN | [Modified architecture](03_modified_architecture/README.md) |

### Main findings

- **Study 1:** Real20 and Real50 achieved 40.49% and 51.99% visible-instance IoU on the same ten reserved videos, versus 54.58% for released OCLR. Both training data size and update budget changed.
- **Study 2:** Full OCLR trained from scratch on 300 balanced synthetic sequences (6.51% of the published 4,608-sequence Syn-Train split), with a 20,000-update budget, achieved 45.51% on DAVIS2017-motion and 61.34% on SegTrack v2, versus local official baselines of 57.34% and 63.81%. The selected checkpoint was at update 18,750. Fine-tuning did not improve validation IoU under the tested configurations.
- **Study 3:** The framewise CNN achieved 59.94% foreground IoU versus 65.14% for released OCLR on a ten-video DAVIS 2016 pilot. It processed cached flow at 41.3 versus 8.6 frames/s on CPU, sacrificing separate object masks and depth ordering. The speed comparison excludes optical-flow estimation.

These are reported experimental results, not a common benchmark across all three studies. Dataset membership, evaluation protocols and output tasks differ. Training-update ratios are not direct measurements of compute savings.

## Getting started

```bash
git clone https://github.com/annalumarti/OCLR-Reproduction.git
cd OCLR-Reproduction
```

Access to this repository requires appropriate GitHub permissions if it is private. Choose the study directory and follow its README. Use separate Python environments where dependencies differ.

- Study 1 uses Google Colab notebooks and external Google Drive resources. Configure the notebook paths and obtain the datasets, flow caches and checkpoints before execution.
- Study 2 provides Python scripts, fixed subset manifests, archived histories, numerical results and figures. Follow its environment and dataset setup instructions. See [verification records](02_synthetic_training_and_finetuning/REPRODUCIBILITY.md).
- Study 3 provides CNN scripts, Colab notebooks, flow preparation instructions and evaluation commands. Follow its setup and checkpoint instructions.

Datasets, optical flows and trained weights are not bundled with this source repository. Obtain them separately according to the study documentation and applicable distribution terms. Full end-to-end reproduction from a fresh environment has not been independently established for all three studies.

### Regenerate Study 2 quantitative figures

After installing the plotting dependencies (NumPy, pandas and Matplotlib), run:

```bash
cd 02_synthetic_training_and_finetuning
python generate_final_figures.py
```

The script uses archived numerical records; no GPU, dataset or checkpoint is required for this step.

## Original research and attribution

This project builds on **Segmenting Moving Objects via an Object-Centric Layered Representation**, Junyu Xie, Weidi Xie and Andrew Zisserman, NeurIPS 2022.

- [Original implementation](https://github.com/jyxarthur/oclr_model)
- [Research paper and supplementary material](https://arxiv.org/abs/2207.02206)
- [Project page](https://www.robots.ox.ac.uk/~vgg/research/oclr/)

The original architecture and research contributions belong to the original authors. Study-specific changes, results and limitations are described in their corresponding directories. Upstream software licenses and third-party notices are retained where applicable. External datasets, checkpoints and dataset-derived imagery remain subject to their respective terms.
