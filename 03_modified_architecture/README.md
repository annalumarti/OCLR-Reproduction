# Modified OCLR architecture

A framewise CNN predicts one visible foreground mask from forward and backward optical flow. This folder reproduces the paper's CNN experiment and the paired comparison with released flow-only OCLR.

## Setup

Run commands from `03_modified_architecture`. Use Python 3.11 or 3.12 in a virtual environment, then install the [PyTorch build for your machine](https://pytorch.org/get-started/locally/) and the remaining dependencies.

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the [OCLR synthetic data](https://github.com/Jyxarthur/OCLR_model#dataset-preparation), [released flow-only checkpoint](https://github.com/Jyxarthur/OCLR_model#training) and [DAVIS 2016](https://davischallenge.org/davis2016/code.html) separately. The examples assume this layout. Synthetic annotations are per-layer PNGs such as `1_00000.png`.

| Root | Required dataset folders |
| --- | --- |
| `Syn-train` | `JPEGImages/`, `AmodalAnnotations/` |
| `Syn-val` | `JPEGImages/`, `AmodalAnnotations/` |
| `DAVIS` | `JPEGImages/480p/`, `Annotations/480p/` |

Save the released checkpoint as `OCLR_flow_only_ckpt.pth`. Its SHA-256 is `ba097ed9a20883985c314bb611cc370128447c2cc7db5c068c5e291f8e16096c`.

## Prepare optical flow

```sh
git clone https://github.com/Jyxarthur/OCLR_model.git upstream
git -C upstream checkout 11acab7f97a9f5c2059127e22d3a2134611b6393
python prepare_flow.py --upstream upstream --root Syn-val --sequences val_subset.txt
python prepare_flow.py --upstream upstream --root DAVIS --davis --sequences davis16_pilot.txt
```

`prepare_flow.py` uses the pinned RAFT code and weights from the upstream checkout. It estimates both adjacent-frame directions at 480 pixels high with 20 iterations, then resizes and rescales the vectors to 128 × 224. The loader expects `Flows_gap1/<sequence>/<frame>.flo` and `Flows_gap-1/<sequence>/<frame>.flo` within each evaluation root.

For the paper's training inputs, obtain the original forward and backward flow cache from experiment 2 from the project team. Convert the original fields only if the cache is still at its source resolution. If that cache is unavailable, the second command regenerates fields for the exact training split.

```sh
python convert_flow.py --source raw-flows --out compact-train
# Alternative when rebuilding the training fields
python prepare_flow.py --upstream upstream --root Syn-train --sequences train300.txt
```

## Train on Colab

```sh
python package_colab_training.py --flows compact-train
```
Zip and save the following folders and files to Google Drive under the name oclr_colab_train300.zip:
Folders: data, models, Syn-train, Syn-val
Scripts: foreground.py, foreground_data.py, utils.py
Text files from data preparation: train300.txt, val_subset.txt

Use `--flows Syn-train` for regenerated training fields. Upload `oclr_colab_train300.zip` to My Drive and run `oclr_colab_train300.ipynb` in a T4 GPU runtime. The run uses 225 epochs, batch size 8, width 16, Adam at 0.001 and seed 0. It saves `best.pt`, `last.pt`, a training log and alternating resume checkpoints under My Drive. The archive used for the paper was about 4.4 GiB. Colab stages both the archive and its extracted contents. Download `best.pt` and `last.pt` to this folder for evaluation.

The optional batch-size benchmark uses the fixed 30-sequence `train_subset.txt`. Run `python prepare_flow.py --upstream upstream --root Syn-train --sequences train_subset.txt`, then `python package_colab_training.py --benchmark --flows Syn-train`. Upload `oclr_colab_pilot.zip` to My Drive and run `oclr_t4_benchmark.ipynb` on a T4.

## Evaluate

Use a CPU PyTorch build to match the paper's timing setup. Both comparisons use 30-frame windows and the supplied lists. The evaluator also accepts the original Colab resume file for epoch 225 passed as `--cnn last.pt`.

```sh
python foreground.py compare --syn-root Syn-val --sequences val_subset.txt --cnn best.pt --oclr OCLR_flow_only_ckpt.pth --threads 12 --out runs/syn-val.json
python foreground.py compare --davis-root DAVIS --sequences davis16_pilot.txt --cnn best.pt --oclr OCLR_flow_only_ckpt.pth --threads 12 --out runs/davis.json --predictions runs/predictions
python foreground.py compare --davis-root DAVIS --sequences davis16_pilot.txt --cnn last.pt --oclr OCLR_flow_only_ckpt.pth --threads 12 --out runs/davis-last.json
```

The JSON includes foreground IoU per video and the equally weighted video mean. For throughput, divide `processed_frames` by `inference_seconds`. Time includes model inference and mask generation. The DAVIS pilot has 472 unique frames and 600 processed frame positions because windows reuse context. RAFT generation and disk I/O are outside the timed interval.

| Comparison | CNN | Released OCLR |
| --- | ---: | ---: |
| Syn-Val12, best checkpoint | 91.79% | 96.77% |
| DAVIS pilot, best checkpoint | 59.94% | 65.14% |
| DAVIS pilot, last checkpoint | 58.51% | 65.14% |

The reported best checkpoint was selected at epoch 88. To check the published scores directly, use the saved project checkpoints and matching flow fields. The original `best.pt` has SHA-256 `586331de4f45b3346303999ba8c8af04b5551895cec439e1e50d9a2695a333c3`. Retraining with a different runtime or regenerated fields can change the selected epoch and scores. CPU speed depends on the machine.

This folder includes the experiment code, notebooks and manifests. The datasets, flow caches and checkpoints are separate inputs. OCLR source files are based on the pinned upstream revision and covered by the included MIT license.
