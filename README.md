# OCLR: Reproduction and Experimental Investigation



## Overview



This project investigates Object-Centric Layered Representation (OCLR) for moving object segmentation, originally introduced at NeurIPS 2022.



The project explores three complementary experimental approaches to investigate training strategies, resource-constrained learning, architectural modifications, and real-world generalization.



## Original Research



**Segmenting Moving Objects via an Object-Centric Layered Representation**



Junyu Xie, Weidi Xie, Andrew Zisserman



Visual Geometry Group, University of Oxford



NeurIPS 2022



- [Original Repository](https://github.com/jyxarthur/oclr_model)

- [Research Paper](https://arxiv.org/abs/2207.02206)

- [Project Page](https://www.robots.ox.ac.uk/~vgg/research/oclr/)



## Experimental Studies



| Study | Investigation | Implementation |

|---|---|---|

| Study 1 | Real-data training | [Real-data training](01_real_data_training/) |

| Study 2 | Synthetic-data training and real-world fine-tuning | [Synthetic training and fine-tuning](02_synthetic_training_and_finetuning/) |

| Study 3 | Modified OCLR architecture | [Modified architecture](03_modified_architecture/) |



### Study 1: Real-Data Training



Investigation of OCLR training using real-world video sequences and segmentation annotations.



Detailed methodology, implementation, and experimental results will be provided in the corresponding study directory.



### Study 2: Synthetic Training and Fine-Tuning



Investigation of resource-constrained synthetic training, real-world fine-tuning, training-budget scaling, and cross-dataset generalization using the original OCLR architecture.



The study includes training from scratch using 300 synthetic video sequences, progressively extended training budgets of 3,000, 10,000, and 20,000 updates, and evaluation against the official pretrained model.



[Complete study documentation](02_synthetic_training_and_finetuning/README.md)



### Study 3: Modified Architecture



Investigation of architectural modifications to the original OCLR implementation.



Detailed methodology, implementation, and experimental results will be provided in the corresponding study directory.



## Repository Organization



Each experimental study is maintained in a separate directory to preserve its implementation, dependencies, configurations, and reproduction workflow.



The final repository is intended to provide study-specific:



- Source code.

- Installation requirements.

- Dataset preparation instructions.

- Training and evaluation commands.

- Experimental configurations.

- Numerical results.

- Reproduction instructions.



## Getting Started



Clone this repository:



```bash

git clone https://github.com/annalumarti/OCLR-Reproduction.git

cd OCLR-Reproduction

```



Navigate to the directory corresponding to the experimental study of interest.



For example:



```bash

cd 02_synthetic_training_and_finetuning

```



Follow the README and installation instructions inside that directory.



Separate Python environments are recommended when the experimental implementations require different dependencies.



Datasets, optical flows, and model weights must be obtained separately according to the instructions provided by each study.



## Reproducibility



Each study maintains its own implementation to minimize conflicts between different architectures, dataset configurations, dependencies, and experimental workflows.



The repository is currently undergoing group integration and reproducibility verification.



Successful execution of all three studies will be verified following integration of the remaining implementations.



## Research Integrity



The original OCLR architecture and research contributions belong to the original authors.



This project investigates additional training strategies, experimental configurations, and architectural approaches for academic research.



Study-specific results, evaluation methodologies, and experimental limitations are documented within their respective directories.



Results obtained using different evaluation configurations should not be interpreted as directly comparable without appropriate qualification.



## Licensing



The original software licenses and relevant third-party notices are preserved within the experimental study directories.



External datasets, pretrained model weights, and dataset-derived imagery remain subject to their respective licenses and distribution terms.



## Acknowledgments



This project builds upon the original OCLR research by Junyu Xie, Weidi Xie, and Andrew Zisserman, together with the associated open-source research tools and datasets.
