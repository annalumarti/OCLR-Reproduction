from pathlib import Path
import argparse
import csv
import random
import time

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.oclr import OCLR
from data.dataloader import FlowLoader

# The repo may expose the utilities in either of these forms.
try:
    import utils as _utils

    if hasattr(_utils, "criterion_amodal_bce"):
        ut = _utils
    else:
        from utils import utils as ut
except ImportError:
    from utils import utils as ut


# ============================================================
# Reproducibility
# ============================================================

SEED = 0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# Project paths
# ============================================================

from project_paths import (
    REPO_DIR,
    PROJECT_DIR,
    SYN_ROOT,
    SYN_TRAIN_ROOT,
    SYN_VAL_ROOT,
    RUN_DIR,
    MANIFEST_DIR,
    CHECKPOINT_DIR as BASE_CHECKPOINT_DIR,
)

TRAIN_ROOT = SYN_TRAIN_ROOT
VAL_ROOT = SYN_VAL_ROOT

CHECKPOINT_DIR = (
    BASE_CHECKPOINT_DIR / "synthetic_subset_extended"
)

TRAIN_MANIFEST = (
    MANIFEST_DIR / "synthetic_train300.txt"
)

VAL_MANIFEST = (
    MANIFEST_DIR / "synthetic_val30.txt"
)

HISTORY_FILE = (
    RUN_DIR
    / "synthetic_extended_training_history.csv"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RUN_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OCLR / dataset settings
# ============================================================

RESOLUTION = (128, 224)

FRAMES = 30

QUERIES = 3

OUT_CHANNELS = 3

IN_CHANNELS = 4

PAIR_LIST = [1, -1]


# ============================================================
# Original repo loss weights
# ============================================================

WEIGHT_AMODAL_BCE = 1.0

WEIGHT_AMODAL_BOUND = 0.2

WEIGHT_MODAL = 0.1

WEIGHT_ORDER = 0.05


# ============================================================
# Helpers
# ============================================================

def read_manifest(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}"
        )

    return [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def verify_subset(
    dataset_root,
    sequences,
    split_name,
):
    image_root = (
        dataset_root
        / "JPEGImages"
    )

    amodal_root = (
        dataset_root
        / "AmodalAnnotations"
    )

    flow_forward_root = (
        dataset_root
        / "Flows_gap1"
    )

    flow_backward_root = (
        dataset_root
        / "Flows_gap-1"
    )

    print(
        f"\nVerifying {split_name}: "
        f"{len(sequences)} sequences"
    )

    for index, sequence in enumerate(
        sequences,
        start=1,
    ):
        image_dir = (
            image_root
            / sequence
        )

        amodal_dir = (
            amodal_root
            / sequence
        )

        forward_dir = (
            flow_forward_root
            / sequence
        )

        backward_dir = (
            flow_backward_root
            / sequence
        )

        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"Missing images: {image_dir}"
            )

        if not amodal_dir.is_dir():
            raise FileNotFoundError(
                f"Missing amodal annotations: "
                f"{amodal_dir}"
            )

        frame_count = len(
            list(
                image_dir.glob("*.jpg")
            )
        )

        forward_count = len(
            list(
                forward_dir.glob("*.flo")
            )
        )

        backward_count = len(
            list(
                backward_dir.glob("*.flo")
            )
        )

        expected_flows = (
            frame_count - 1
        )

        if frame_count != FRAMES:
            raise RuntimeError(
                f"{split_name}/{sequence}: "
                f"expected {FRAMES} frames, "
                f"found {frame_count}"
            )

        if forward_count != expected_flows:
            raise RuntimeError(
                f"{split_name}/{sequence}: "
                f"forward flows "
                f"{forward_count}/"
                f"{expected_flows}"
            )

        if backward_count != expected_flows:
            raise RuntimeError(
                f"{split_name}/{sequence}: "
                f"backward flows "
                f"{backward_count}/"
                f"{expected_flows}"
            )

        if (
            index % 50 == 0
            or index == len(sequences)
        ):
            print(
                f"  verified "
                f"{index}/"
                f"{len(sequences)}"
            )

    print(
        f"{split_name}: verification PASSED"
    )


def make_dataset(
    dataset_root,
    sequences,
    train,
):
    image_dir = str(
        dataset_root
        / "JPEGImages"
    )

    flow_dir = str(
        dataset_root
        / "Flows_gap1"
    )

    # This folder intentionally does not need to exist.
    # FlowLoader replaces "Annotations" with
    # "AmodalAnnotations" when amodal=True.
    annotation_dir = str(
        dataset_root
        / "Annotations"
    )

    data_dir = [
        flow_dir,
        image_dir,
        annotation_dir,
    ]

    dataset = FlowLoader(
        data_dir=data_dir,
        resolution=RESOLUTION,
        pair_list=PAIR_LIST,
        data_seq=sequences,
        dataset="Syn",
        train=train,
        out_channels=OUT_CHANNELS,
        gt_res=RESOLUTION,
        frames=FRAMES,
        amodal=True,
    )

    return dataset


def make_modal_ground_truth(
    gt_am,
):
    ordering = torch.from_numpy(
        np.arange(
            gt_am.size()[2]
        )
    ).long()

    gt_m = ut.find_recon_mask(
        gt_am,
        ordering,
    )

    return gt_m


def prepare_flow(
    flow,
    device,
):
    flow = (
        flow.float()
        .to(
            device,
            non_blocking=True,
        )
    )

    flow = einops.rearrange(
        flow,
        "b t g c h w -> b t (g c) h w",
    )

    return flow


def set_learning_rate(
    optimizer,
    base_lr,
    step,
    warmup_steps,
    decay_steps,
):
    if (
        warmup_steps > 0
        and step <= warmup_steps
    ):
        lr = (
            base_lr
            * step
            / warmup_steps
        )

    else:
        decay_count = sum(
            step >= milestone
            for milestone in decay_steps
        )

        lr = (
            base_lr
            * (
                0.5
                ** decay_count
            )
        )

    for group in optimizer.param_groups:
        group["lr"] = lr

    return lr


def calculate_losses(
    model,
    flow,
    gt_am,
):
    gt_m = (
        make_modal_ground_truth(
            gt_am
        )
    )

    mask_am_raw, order_raw = (
        model(flow)
    )

    mask_am_raw = torch.nan_to_num(
        mask_am_raw,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    order_raw = torch.nan_to_num(
        order_raw,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    (
        mask_am_raw,
        order_raw,
    ) = ut.hungarian_matcher(
        mask_am_raw,
        gt_am,
        [
            mask_am_raw,
            order_raw,
        ],
    )

    loss_amodal_bce = (
        WEIGHT_AMODAL_BCE
        * ut.criterion_amodal_bce(
            mask_am_raw,
            gt_am,
        )
    )

    loss_amodal_bound = (
        WEIGHT_AMODAL_BOUND
        * ut.criterion_amodal_bound(
            mask_am_raw,
            gt_am,
        )
    )

    mask_am = (
        mask_am_raw.sigmoid()
    )

    mask_m = (
        ut.amodal_to_modal_soft(
            mask_am,
            order_raw,
        )
    )

    loss_modal = (
        WEIGHT_MODAL
        * ut.criterion_modal(
            mask_m,
            gt_m,
        )
    )

    loss_order = (
        WEIGHT_ORDER
        * ut.criterion_order(
            order_raw,
            gt_am,
        )
    )

    total_loss = (
        loss_amodal_bce
        + loss_amodal_bound
        + loss_modal
        + loss_order
    )

    return {
        "total": total_loss,
        "amodal_bce": (
            loss_amodal_bce
        ),
        "amodal_bound": (
            loss_amodal_bound
        ),
        "modal": loss_modal,
        "order": loss_order,
        "mask_am": mask_am,
        "mask_m": mask_m,
        "gt_m": gt_m,
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
):
    model.eval()

    modal_ious = []
    amodal_ious = []

    for sample in loader:
        flow, gt_am, _ = sample

        gt_am = (
            gt_am.float()
            .to(
                device,
                non_blocking=True,
            )
        )

        gt_m = (
            make_modal_ground_truth(
                gt_am
            )
        )

        flow = prepare_flow(
            flow,
            device,
        )

        (
            mask_am_raw,
            order_raw,
        ) = model(flow)

        mask_am_raw = (
            torch.nan_to_num(
                mask_am_raw,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        )

        order_raw = (
            torch.nan_to_num(
                order_raw,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        )

        mask_am = (
            mask_am_raw.sigmoid()
        )

        mask_m = (
            ut.amodal_to_modal_soft(
                mask_am,
                order_raw,
            )
        )

        for batch_index in range(
            mask_m.size()[0]
        ):
            modal_ious.extend(
                ut.hungarian_iou(
                    mask_m[
                        batch_index
                    ],
                    gt_m[
                        batch_index
                    ],
                )
            )

            amodal_ious.extend(
                ut.hungarian_iou(
                    mask_am[
                        batch_index
                    ],
                    gt_am[
                        batch_index
                    ],
                )
            )

    model.train()

    modal_mean = float(
        np.mean(
            np.asarray(
                modal_ious,
                dtype=np.float64,
            )
        )
    )

    amodal_mean = float(
        np.mean(
            np.asarray(
                amodal_ious,
                dtype=np.float64,
            )
        )
    )

    return (
        modal_mean,
        amodal_mean,
    )


def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    loss,
    val_modal,
    val_amodal,
    args,
):
    torch.save(
        {
            "iteration": step,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "loss": loss,
            "val_modal_iou":
                val_modal,
            "val_amodal_iou":
                val_amodal,
            "base_lr":
                args.lr,
            "batch_size":
                args.batch_size,
            "seed":
                SEED,
            "train_sequences":
                300,
            "val_sequences":
                30,
        },
        path,
    )


def write_history_header():
    if HISTORY_FILE.exists():
        return

    with HISTORY_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "step",
                "lr",
                "train_total_loss",
                "train_amodal_bce",
                "train_amodal_bound",
                "train_modal",
                "train_order",
                "val_modal_iou",
                "val_amodal_iou",
            ]
        )


def append_history(
    step,
    lr,
    loss_values,
    val_modal,
    val_amodal,
):
    with HISTORY_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                step,
                lr,
                loss_values["total"],
                loss_values["amodal_bce"],
                loss_values[
                    "amodal_bound"
                ],
                loss_values["modal"],
                loss_values["order"],
                val_modal,
                val_amodal,
            ]
        )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
    )

    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--decay_steps",
        type=str,
        default="1500,2500",
    )

    parser.add_argument(
        "--eval_every",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--log_every",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--smoke_test",
        action="store_true",
    )

    args = parser.parse_args()

    decay_steps = [
        int(value)
        for value
        in args.decay_steps.split(",")
        if value.strip()
    ]

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 72)

    print(
        "OCLR SYNTHETIC SUBSET "
        "TRAINING"
    )

    print("=" * 72)

    print(
        f"Device: {device}"
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    print(
        f"Train manifest: "
        f"{TRAIN_MANIFEST}"
    )

    print(
        f"Val manifest: "
        f"{VAL_MANIFEST}"
    )

    train_sequences = (
        read_manifest(
            TRAIN_MANIFEST
        )
    )

    val_sequences = (
        read_manifest(
            VAL_MANIFEST
        )
    )

    if len(train_sequences) != 300:
        raise RuntimeError(
            "Expected 300 train "
            f"sequences, found "
            f"{len(train_sequences)}"
        )

    if len(val_sequences) != 30:
        raise RuntimeError(
            "Expected 30 validation "
            f"sequences, found "
            f"{len(val_sequences)}"
        )

    verify_subset(
        TRAIN_ROOT,
        train_sequences,
        "TRAIN",
    )

    verify_subset(
        VAL_ROOT,
        val_sequences,
        "VAL",
    )

    train_dataset = make_dataset(
        TRAIN_ROOT,
        train_sequences,
        train=True,
    )

    val_dataset = make_dataset(
        VAL_ROOT,
        val_sequences,
        train=False,
    )

    print(
        "\nTrain samples:",
        len(train_dataset),
    )

    print(
        "Validation samples:",
        len(val_dataset),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    model = OCLR(
        IN_CHANNELS,
        OUT_CHANNELS,
        num_query=QUERIES,
    )

    if device.type != "cuda":
        raise RuntimeError("CUDA unavailable. Training aborted.")

    torch.cuda.set_per_process_memory_fraction(0.85, 0)

    model.to(
        device
    )

    total_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"\nTotal parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        "Training mode: "
        "FULL MODEL - EXTENDED TRAINING"
    )

    print(
        "\nLoss weights:"
    )

    print(
        "  amodal BCE   = "
        f"{WEIGHT_AMODAL_BCE}"
    )

    print(
        "  boundary     = "
        f"{WEIGHT_AMODAL_BOUND}"
    )

    print(
        "  modal        = "
        f"{WEIGHT_MODAL}"
    )

    print(
        "  ordering     = "
        f"{WEIGHT_ORDER}"
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    start_step = 0

    best_modal = -1.0

    if args.resume is not None:
        resume_path = Path(
            args.resume
        )

        print(
            "\nResuming from:",
            resume_path,
        )

        checkpoint = torch.load(
            resume_path,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state_dict"
            ]
        )

        start_step = int(
            checkpoint[
                "iteration"
            ]
        )

        best_modal = float(
            checkpoint.get(
                "val_modal_iou",
                -1.0,
            )
        )

        print(
            f"Resume step: "
            f"{start_step}"
        )

    if args.smoke_test:
        print(
            "\n"
            + "=" * 72
        )

        print(
            "SMOKE TEST MODE"
        )

        print(
            "One full forward + "
            "backward + optimizer "
            "update."
        )

        print(
            "No long training run "
            "will start."
        )

        print(
            "=" * 72
        )

        model.train()

        sample = next(
            iter(train_loader)
        )

        flow, gt_am, _ = sample

        gt_am = (
            gt_am.float()
            .to(
                device,
                non_blocking=True,
            )
        )

        flow = prepare_flow(
            flow,
            device,
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        optimizer.zero_grad(
            set_to_none=True
        )

        start = time.time()

        losses = calculate_losses(
            model,
            flow,
            gt_am,
        )

        losses["total"].backward()

        nn.utils.clip_grad_value_(
            model.parameters(),
            clip_value=5.0,
        )

        optimizer.step()

        elapsed = (
            time.time()
            - start
        )

        print(
            f"\nSmoke loss total: "
            f"{losses['total'].item():.6f}"
        )

        print(
            "  amodal BCE: "
            f"{losses['amodal_bce'].item():.6f}"
        )

        print(
            "  boundary:   "
            f"{losses['amodal_bound'].item():.6f}"
        )

        print(
            "  modal:      "
            f"{losses['modal'].item():.6f}"
        )

        print(
            "  ordering:   "
            f"{losses['order'].item():.6f}"
        )

        print(
            f"Elapsed: "
            f"{elapsed:.2f} sec"
        )

        if torch.cuda.is_available():
            peak_allocated = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved()
                / 1024**3
            )

            print(
                f"Peak GPU allocated: "
                f"{peak_allocated:.2f} GB"
            )

            print(
                f"Peak GPU reserved:  "
                f"{peak_reserved:.2f} GB"
            )

        print(
            "\nSMOKE TEST PASSED"
        )

        return

    print(
        "\n"
        + "=" * 72
    )

    print(
        "FULL TRAINING SETTINGS"
    )

    print(
        f"Steps: {args.steps}"
    )

    print(
        f"Batch size: "
        f"{args.batch_size}"
    )

    print(
        f"Base LR: {args.lr}"
    )

    print(
        f"Warmup: "
        f"{args.warmup_steps}"
    )

    print(
        "Decay milestones: "
        f"{decay_steps}"
    )

    print(
        f"Validation every: "
        f"{args.eval_every}"
    )

    print(
        "=" * 72
    )

    write_history_header()

    # --------------------------------------------------------
    # Initial random-model validation.
    # --------------------------------------------------------

    if start_step == 0:
        print(
            "\nEvaluating random "
            "initialization at step 0..."
        )

        initial_modal, initial_amodal = (
            evaluate(
                model,
                val_loader,
                device,
            )
        )

        print(
            f"STEP 0 VAL | "
            f"modal IoU "
            f"{initial_modal:.4f} | "
            f"amodal IoU "
            f"{initial_amodal:.4f}"
        )

    model.train()

    train_iterator = iter(
        train_loader
    )

    running = {
        "total": 0.0,
        "amodal_bce": 0.0,
        "amodal_bound": 0.0,
        "modal": 0.0,
        "order": 0.0,
    }

    running_count = 0

    overall_start = time.time()

    for step in range(
        start_step + 1,
        args.steps + 1,
    ):
        try:
            sample = next(
                train_iterator
            )

        except StopIteration:
            train_iterator = iter(
                train_loader
            )

            sample = next(
                train_iterator
            )

        flow, gt_am, _ = sample

        gt_am = (
            gt_am.float()
            .to(
                device,
                non_blocking=True,
            )
        )

        flow = prepare_flow(
            flow,
            device,
        )

        lr = set_learning_rate(
            optimizer,
            args.lr,
            step,
            args.warmup_steps,
            decay_steps,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        step_start = time.time()

        losses = calculate_losses(
            model,
            flow,
            gt_am,
        )

        losses[
            "total"
        ].backward()

        nn.utils.clip_grad_value_(
            model.parameters(),
            clip_value=5.0,
        )

        optimizer.step()

        step_seconds = (
            time.time()
            - step_start
        )

        for key in running:
            running[key] += float(
                losses[key]
                .detach()
                .cpu()
                .item()
            )

        running_count += 1

        if (
            step % args.log_every
            == 0
            or step == 1
        ):
            avg_total = (
                running["total"]
                / running_count
            )

            elapsed_minutes = (
                time.time()
                - overall_start
            ) / 60.0

            print(
                f"STEP "
                f"{step}/{args.steps} | "
                f"loss "
                f"{avg_total:.6f} | "
                f"lr "
                f"{lr:.2e} | "
                f"step "
                f"{step_seconds:.2f}s | "
                f"total "
                f"{elapsed_minutes:.1f}m"
            )

        should_eval = (
            step
            % args.eval_every
            == 0
            or step
            == args.steps
        )

        if should_eval:
            averages = {
                key:
                running[key]
                / max(
                    running_count,
                    1,
                )
                for key in running
            }

            print(
                f"\nEvaluating at "
                f"step {step}..."
            )

            (
                val_modal,
                val_amodal,
            ) = evaluate(
                model,
                val_loader,
                device,
            )

            print(
                f"STEP {step} VAL | "
                f"modal IoU "
                f"{val_modal:.4f} | "
                f"amodal IoU "
                f"{val_amodal:.4f}"
            )

            print(
                "Average training "
                "losses since last eval:"
            )

            print(
                f"  total:        "
                f"{averages['total']:.6f}"
            )

            print(
                f"  amodal BCE:   "
                f"{averages['amodal_bce']:.6f}"
            )

            print(
                f"  boundary:     "
                f"{averages['amodal_bound']:.6f}"
            )

            print(
                f"  modal:        "
                f"{averages['modal']:.6f}"
            )

            print(
                f"  ordering:     "
                f"{averages['order']:.6f}"
            )

            latest_path = (
                CHECKPOINT_DIR
                / "latest.pth"
            )

            save_checkpoint(
                latest_path,
                model,
                optimizer,
                step,
                averages["total"],
                val_modal,
                val_amodal,
                args,
            )

            numbered_path = (
                CHECKPOINT_DIR
                / (
                    f"step_{step:05d}_"
                    f"modal_"
                    f"{val_modal:.4f}_"
                    f"amodal_"
                    f"{val_amodal:.4f}.pth"
                )
            )

            save_checkpoint(
                numbered_path,
                model,
                optimizer,
                step,
                averages["total"],
                val_modal,
                val_amodal,
                args,
            )

            if val_modal > best_modal:
                best_modal = (
                    val_modal
                )

                best_path = (
                    CHECKPOINT_DIR
                    / "best_modal.pth"
                )

                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    step,
                    averages[
                        "total"
                    ],
                    val_modal,
                    val_amodal,
                    args,
                )

                print(
                    "NEW BEST MODAL "
                    f"VALIDATION IoU: "
                    f"{best_modal:.4f}"
                )

            append_history(
                step,
                lr,
                averages,
                val_modal,
                val_amodal,
            )

            print(
                f"Saved checkpoint "
                f"at step {step}\n"
            )

            running = {
                "total": 0.0,
                "amodal_bce": 0.0,
                "amodal_bound": 0.0,
                "modal": 0.0,
                "order": 0.0,
            }

            running_count = 0

    total_hours = (
        time.time()
        - overall_start
    ) / 3600.0

    print(
        "\n"
        + "=" * 72
    )

    print(
        "SYNTHETIC TRAINING COMPLETE"
    )

    print(
        f"Best validation "
        f"modal IoU: "
        f"{best_modal:.4f}"
    )

    print(
        f"Total runtime: "
        f"{total_hours:.2f} hours"
    )

    print(
        f"Checkpoints: "
        f"{CHECKPOINT_DIR}"
    )

    print(
        f"History CSV: "
        f"{HISTORY_FILE}"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()