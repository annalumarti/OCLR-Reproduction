# Study 1: Real-Data Training

## Overview

This study investigates the performance of Object-Centric Layered Representation (OCLR) when trained using real-world video sequences rather than relying solely on synthetic pretraining.

The experiments explore how training data size and training duration affect motion segmentation performance and generalization to unseen video sequences.

## Experimental Setup

The study explores the following experiments:

- **Real5:** Initial training using 5 real video sequences.
- **Real20:** Expanded training using 20 real video sequences.
- **Real50:** Further expanded training using 50 real video sequences.
- **Synthetic-to-Real Fine-Tuning:** Investigates adapting the official synthetic-pretrained OCLR model using real video data.

## Evaluation

Model performance is evaluated using visible-object mask Intersection over Union (IoU).

Experiments include:
- Validation using real-world video sequences.
- Comparison between real-data-trained and official synthetic-pretrained models.
- Final evaluation on 10 reserved test sequences.
- Qualitative analysis of segmentation predictions.

## Implementation

The experiments were conducted using Google Colab and require access to the DAVIS dataset, optical-flow data, and relevant model checkpoints.

Some notebooks use Google Drive for storing datasets, checkpoints, and experimental outputs.

Refer to the individual notebooks for implementation details and reproduction instructions.

## Results

Quantitative and qualitative results are provided alongside the corresponding experimental notebooks and supporting result files.
