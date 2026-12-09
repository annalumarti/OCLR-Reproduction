from project_paths import DATA_ROOT, OFFICIAL_CHECKPOINT, REPO_DIR, RUN_DIR
from pathlib import Path
import os
import csv
import json
import time
import random
import argparse

import numpy as np
import torch
import einops

from torch.utils.data import DataLoader

import utils as ut
from data.dataloader import FlowLoader
from models.oclr import OCLR


# ============================================================
# EXPERIMENT 2
# Heatmap + decoder adaptation
# ============================================================

RESOLUTION = (128, 224)
FRAMES = 30
QUERIES = 3
GAPS = [1, -1]

TRAIN_SEQUENCES = [
    "breakdance",
    "car-shadow",
    "cows",
    "dance-twirl",
    "dog",
    "drift-straight",
    "goat",
    "gold-fish",
    "horsejump-high",
    "india",
    "kite-surf",
    "lab-coat",
    "libby",
    "mbike-trick",
    "motocross-jump",
    "paragliding-launch",
    "parkour",
    "scooter-black",
    "shooting",
    "soapbox",
]

VAL_SEQUENCES = [
    "bike-packing",
    "blackswan",
    "car-roundabout",
    "judo",
    "pigs",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def make_datasets(project_root):
    data_root = DATA_ROOT

    image_root = (
        data_root
        / "DAVIS2017"
        / "DAVIS"
        / "JPEGImages"
        / "480p"
    )

    mask_root = (
        data_root
        / "DAVIS17motion"
        / "Annotations"
        / "480p"
    )

    flow_root = data_root / "Flows_gap1"

    data_dirs = [
        str(flow_root),
        str(image_root),
        str(mask_root),
    ]

    train_dataset = FlowLoader(
        data_dir=data_dirs,
        resolution=RESOLUTION,
        pair_list=GAPS,
        data_seq=TRAIN_SEQUENCES,
        dataset="DAVIS17m",
        train=True,
        out_channels=QUERIES,
        gt_res=None,
        frames=FRAMES,
        amodal=False,
    )

    val_dataset = FlowLoader(
        data_dir=data_dirs,
        resolution=RESOLUTION,
        pair_list=GAPS,
        data_seq=VAL_SEQUENCES,
        dataset="DAVIS17m",
        train=False,
        out_channels=QUERIES,
        gt_res=None,
        frames=FRAMES,
        amodal=False,
    )

    return train_dataset, val_dataset


def prepare_flow(flow, device):
    flow = flow.float().to(
        device,
        non_blocking=True,
    )

    flow = einops.rearrange(
        flow,
        "b t g c h w -> b t (g c) h w",
    )

    return flow


@torch.no_grad()
def validate(model, val_loader, val_dataset, device):
    model.eval()

    scores_by_video = {
        sequence: []
        for sequence in VAL_SEQUENCES
    }

    for batch_index, batch in enumerate(val_loader):
        flow, gt_visible, _ = batch

        flow = prepare_flow(
            flow,
            device,
        )

        gt_visible = gt_visible.float().to(
            device,
            non_blocking=True,
        )

        mask_am_raw, order_raw = model(flow)

        mask_am = torch.nan_to_num(
            mask_am_raw.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).sigmoid()

        order_raw = torch.nan_to_num(
            order_raw.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        mask_modal = ut.amodal_to_modal_hard(
            mask_am,
            order_raw,
        )

        frame_ious = ut.hungarian_iou(
            mask_modal[0],
            gt_visible[0],
        )

        sample_names = val_dataset.samples[
            batch_index
        ]

        sequence = Path(
            sample_names[0]
        ).parts[0]

        scores_by_video[sequence].extend(
            float(value)
            for value in frame_ious
        )

    per_video = {}

    for sequence in VAL_SEQUENCES:
        values = scores_by_video[sequence]

        if values:
            per_video[sequence] = float(
                np.mean(values)
            )
        else:
            per_video[sequence] = float("nan")

    valid_scores = [
        value
        for value in per_video.values()
        if np.isfinite(value)
    ]

    mean_iou = float(
        np.mean(valid_scores)
    )

    return mean_iou, per_video


def modal_training_loss(
    model,
    flow,
    gt_visible,
):
    # Float32 intentionally:
    # OCLR transformer uses -1e9 attention masking,
    # which overflows float16.
    mask_am_raw, order_raw = model(flow)

    mask_am_raw = torch.nan_to_num(
        mask_am_raw.float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    order_raw = torch.nan_to_num(
        order_raw.float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    mask_am = mask_am_raw.sigmoid()

    predicted_modal = (
        ut.amodal_to_modal_soft(
            mask_am,
            order_raw,
        )
    )

    # Hungarian assignment itself is discrete.
    # Detached predictions determine only the
    # object-query assignment.
    matching_logits = torch.logit(
        predicted_modal.detach().clamp(
            1e-5,
            1.0 - 1e-5,
        )
    )

    matched_modal, = (
        ut.hungarian_matcher(
            matching_logits,
            gt_visible,
            [predicted_modal],
        )
    )

    loss = ut.criterion_modal(
        matched_modal,
        gt_visible,
    )

    return loss


def atomic_save(payload, path):
    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        payload,
        temporary,
    )

    os.replace(
        temporary,
        path,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-6,
    )

    parser.add_argument(
        "--eval_every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    repo_root = Path(
        __file__
    ).resolve().parent

    project_root = REPO_DIR

    checkpoint_path = OFFICIAL_CHECKPOINT

    output_dir = (
        project_root
        / "checkpoints"
        / "heatmap_decoder_finetune"
    )

    run_dir = (
        RUN_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = (
        run_dir
        / "heatmap_decoder_history.csv"
    )

    config_path = (
        run_dir
        / "heatmap_decoder_config.json"
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. "
            "Refusing to train on CPU."
        )

    device = torch.device("cuda")

    set_seed(args.seed)

    print("=" * 68)
    print(
        "OCLR EXPERIMENT 2: "
        "HEATMAP + DECODER FINE-TUNE"
    )
    print("=" * 68)

    print(
        "Device:",
        torch.cuda.get_device_name(0),
    )

    print(
        "Checkpoint:",
        checkpoint_path,
    )

    print(
        "Training videos:",
        len(TRAIN_SEQUENCES),
    )

    print(
        "Validation videos:",
        len(VAL_SEQUENCES),
    )

    print(
        "Frames per sample:",
        FRAMES,
    )

    print(
        "Learning rate:",
        args.lr,
    )

    print(
        "Requested steps:",
        args.steps,
    )

    print("=" * 68)

    train_dataset, val_dataset = (
        make_datasets(project_root)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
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

    print(
        "Train groups:",
        len(train_dataset),
    )

    print(
        "Validation groups:",
        len(val_dataset),
    )

    model = OCLR(
        4,
        3,
        num_query=3,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    print(
        "Loaded official pretrained "
        "checkpoint iteration",
        checkpoint.get(
            "iteration",
            "unknown",
        ),
    )

    # ========================================================
    # Freeze entire pretrained OCLR first
    # ========================================================

    for parameter in model.parameters():
        parameter.requires_grad = False

    # ========================================================
    # EXPERIMENT 2:
    #
    # Train:
    #   1. heatmap
    #   2. decoder_am
    #
    # Frozen:
    #   encoder
    #   transformer encoder
    #   transformer decoder
    #   learned object queries
    #   ordering head
    # ========================================================

    for parameter in model.heatmap.parameters():
        parameter.requires_grad = True

    for parameter in model.decoder_am.parameters():
        parameter.requires_grad = True

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    trainable_count = sum(
        parameter.numel()
        for parameter
        in trainable_parameters
    )

    total_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    print(
        "Trainable parameters:",
        f"{trainable_count:,}",
    )

    print(
        "Total parameters:",
        f"{total_count:,}",
    )

    print(
        "Trainable fraction:",
        f"{100.0 * trainable_count / total_count:.2f}%",
    )

    print(
        "Trainable modules: "
        "heatmap + decoder_am"
    )

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.lr,
    )

    experiment_config = {
        "experiment": 2,
        "description": (
            "heatmap + decoder_am adaptation"
        ),
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "eval_every": args.eval_every,
        "frames": FRAMES,
        "resolution": list(RESOLUTION),
        "queries": QUERIES,
        "gaps": GAPS,
        "train_sequences": TRAIN_SEQUENCES,
        "val_sequences": VAL_SEQUENCES,
        "objective": (
            "visible/modal BCE only"
        ),
        "trainable_modules": [
            "heatmap",
            "decoder_am",
        ],
        "frozen_core": [
            "encoder",
            "transformer_enc",
            "transformer_dec",
            "object_queries",
            "classhead",
        ],
        "initial_checkpoint": str(
            checkpoint_path
        ),
    }

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_config,
            file,
            indent=2,
        )

    # Keep frozen components in inference mode.
    model.eval()

    model.heatmap.train()
    model.decoder_am.train()

    # ========================================================
    # SMOKE TEST
    # ========================================================

    if args.smoke:
        print()
        print(
            "Running ONE-BATCH "
            "backward safety test..."
        )

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        batch = next(
            iter(train_loader)
        )

        flow, gt_visible, _ = batch

        flow = prepare_flow(
            flow,
            device,
        )

        gt_visible = (
            gt_visible
            .float()
            .to(
                device,
                non_blocking=True,
            )
        )

        optimizer.zero_grad(
            set_to_none=True,
        )

        loss = modal_training_loss(
            model,
            flow,
            gt_visible,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
        )

        peak_allocated = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved()
            / 1024**3
        )

        print(
            "SMOKE TEST SUCCESS"
        )

        print(
            f"Loss: {loss.item():.6f}"
        )

        print(
            "Peak GPU allocated:",
            f"{peak_allocated:.2f} GB",
        )

        print(
            "Peak GPU reserved:",
            f"{peak_reserved:.2f} GB",
        )

        print(
            "No optimizer step "
            "was performed."
        )

        return

    # ========================================================
    # STEP-0 BASELINE
    # ========================================================

    print()
    print(
        "Evaluating official pretrained "
        "checkpoint on fixed validation set..."
    )

    baseline_iou, baseline_per_video = (
        validate(
            model,
            val_loader,
            val_dataset,
            device,
        )
    )

    print()

    print(
        f"STEP 0 VALIDATION IoU: "
        f"{baseline_iou:.4f}"
    )

    for sequence, score in (
        baseline_per_video.items()
    ):
        print(
            f"  {sequence:22} "
            f"{score:.4f}"
        )

    best_iou = baseline_iou
    best_step = 0

    csv_header = [
        "step",
        "train_loss",
        "val_iou",
        "elapsed_minutes",
    ] + VAL_SEQUENCES

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            csv_header
        )

        writer.writerow(
            [
                0,
                "",
                baseline_iou,
                0.0,
            ]
            + [
                baseline_per_video[s]
                for s in VAL_SEQUENCES
            ]
        )

    train_iterator = iter(
        train_loader
    )

    start_time = time.time()

    last_loss = float("nan")

    print()
    print("=" * 68)

    print(
        "STARTING EXPERIMENT 2 FINE-TUNING"
    )

    print("=" * 68)

    for step in range(
        1,
        args.steps + 1,
    ):

        try:
            batch = next(
                train_iterator
            )

        except StopIteration:
            train_iterator = iter(
                train_loader
            )

            batch = next(
                train_iterator
            )

        flow, gt_visible, _ = batch

        flow = prepare_flow(
            flow,
            device,
        )

        gt_visible = (
            gt_visible
            .float()
            .to(
                device,
                non_blocking=True,
            )
        )

        # Frozen modules stay fixed.
        model.eval()

        # Only these two modules adapt.
        model.heatmap.train()
        model.decoder_am.train()

        optimizer.zero_grad(
            set_to_none=True,
        )

        loss = modal_training_loss(
            model,
            flow,
            gt_visible,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at "
                f"step {step}: "
                f"{loss.item()}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
        )

        optimizer.step()

        last_loss = float(
            loss.detach().cpu()
        )

        if (
            step == 1
            or step % 10 == 0
        ):
            elapsed_minutes = (
                time.time()
                - start_time
            ) / 60.0

            allocated = (
                torch.cuda.memory_allocated()
                / 1024**3
            )

            print(
                f"step {step:4d}/{args.steps} "
                f"| loss {last_loss:.6f} "
                f"| elapsed "
                f"{elapsed_minutes:.1f} min "
                f"| GPU "
                f"{allocated:.2f} GB"
            )

        if (
            step % args.eval_every == 0
            or step == args.steps
        ):

            val_iou, per_video = validate(
                model,
                val_loader,
                val_dataset,
                device,
            )

            elapsed_minutes = (
                time.time()
                - start_time
            ) / 60.0

            print()

            print(
                f"STEP {step} "
                f"VALIDATION IoU: "
                f"{val_iou:.4f}"
            )

            for sequence, score in (
                per_video.items()
            ):
                print(
                    f"  {sequence:22} "
                    f"{score:.4f}"
                )

            payload = {
                "experiment": 2,
                "step": step,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_iou": val_iou,
                "train_loss": last_loss,
                "trainable_modules": [
                    "heatmap",
                    "decoder_am",
                ],
                "learning_rate":
                    args.lr,
                "train_sequences":
                    TRAIN_SEQUENCES,
                "val_sequences":
                    VAL_SEQUENCES,
            }

            latest_path = (
                output_dir
                / "latest.pth"
            )

            atomic_save(
                payload,
                latest_path,
            )

            if val_iou > best_iou:
                best_iou = val_iou
                best_step = step

                best_path = (
                    output_dir
                    / "best.pth"
                )

                atomic_save(
                    payload,
                    best_path,
                )

                print(
                    "*** NEW BEST "
                    "VALIDATION MODEL ***"
                )

            with open(
                history_path,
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
                        last_loss,
                        val_iou,
                        elapsed_minutes,
                    ]
                    + [
                        per_video[s]
                        for s
                        in VAL_SEQUENCES
                    ]
                )

            print(
                f"Best so far: "
                f"{best_iou:.4f} "
                f"at step "
                f"{best_step}"
            )

            print()

    total_minutes = (
        time.time()
        - start_time
    ) / 60.0

    print("=" * 68)
    print(
        "EXPERIMENT 2 COMPLETE"
    )

    print(
        f"Best validation IoU: "
        f"{best_iou:.4f}"
    )

    print(
        f"Best step: "
        f"{best_step}"
    )

    print(
        f"Total training time: "
        f"{total_minutes:.1f} minutes"
    )

    if best_step == 0:
        print(
            "No fine-tuned checkpoint "
            "beat the pretrained baseline."
        )

        print(
            "Official pretrained model "
            "remains the selected model."
        )

    else:
        print(
            "Best checkpoint:",
            output_dir / "best.pth",
        )

    print(
        "Latest checkpoint:",
        output_dir / "latest.pth",
    )

    print(
        "History CSV:",
        history_path,
    )

    print("=" * 68)


if __name__ == "__main__":
    main()