\# Reproducibility and Compatibility Verification



\## Overview



Following integration into the combined group repository,

the Synthetic-300 implementation underwent additional

functional and device compatibility verification.



\## Portability Improvements



The original OCLR implementation contained automatic CUDA

device assignments that could cause device mismatches when

running inference on the CPU.



The following components were updated:



\- Modal mask reconstruction.

\- Reconstruction factor calculation.

\- Amodal-to-modal conversion.

\- Hungarian object matching.

\- Object ordering loss.

\- Temporal positional embeddings.

\- Spatiotemporal positional embeddings.

\- Transformer attention masks.

\- Motion query embeddings.



Intermediate tensors now follow the device of their

corresponding inputs.



Positional grids are registered as non-persistent buffers

to preserve compatibility with existing model checkpoints.



The trainable architecture and parameter count remain

unchanged at 20,660,932 parameters.



\## Verification Results



| Test | Result |

|---|---|

| Original tracked files preserved during relocation | 96/96 |

| External resource accessibility | 13/13 |

| Synthetic training sequence verification | 300/300 |

| Synthetic validation sequence verification | 30/30 |

| Validation batch loading | Passed |

| Strict checkpoint compatibility | 4/4 |

| CPU sample inference | Passed |

| CUDA sample inference | Passed |

| Archived training history records | 80/80 |

| Quantitative figure regeneration | 5/5 |

| Qualitative figure regeneration | 7/7 |



\## CPU and GPU Inference Comparison



The selected Synthetic-300 20K checkpoint was evaluated

on the same individual synthetic validation sequence.



| Metric | CPU | CUDA |

|---|---:|---:|

| Modal IoU | 79.284644% | 79.285243% |

| Amodal IoU | 78.986220% | 78.986601% |



The observed differences were negligible.



These results describe one validation sequence, not the

complete synthetic validation dataset.



\## Running the Verification Scripts



Run the following commands from this study directory

after installing the required dependencies and configuring

the dataset and checkpoint locations.



\### Checkpoint Compatibility



&#x20;   python verify\_checkpoints.py



\### Dataset Verification



&#x20;   python verify\_dataset.py



\### CPU Inference



&#x20;   python verify\_inference.py



\### CUDA Inference



&#x20;   python verify\_inference\_gpu.py



CUDA inference requires a compatible NVIDIA GPU and

PyTorch installation.



The required datasets and checkpoints must be obtained

separately, as described in README.md.



\## Visualization Verification



All five quantitative figures were successfully

regenerated from the archived numerical records.



All seven qualitative figures were successfully

regenerated using existing prediction masks, original

RGB frames, and ground-truth annotations.



Six qualitative sequences were processed without errors.



\## Tested Environment



\- Windows 11

\- Python 3.11

\- PyTorch 2.14.1+cu132

\- Torchvision 0.29.1+cu132

\- NVIDIA GeForce RTX 5050 Laptop GPU

\- CPU inference using two PyTorch CPU threads



\## Remaining Limitations



\- Full CPU training support has not been established.

\- Complete benchmark regression testing following the

&#x20; device compatibility corrections remains unverified.

\- Full training reproduction has not been repeated.

\- Installation in a fresh Python environment remains

&#x20; to be independently verified.

\- Cross-platform compatibility remains unverified.

\- The verification results apply to this experimental

&#x20; study, not the other group implementations.



No additional training was performed during these tests.



The original experimental checkpoints and recorded

results were preserved.
