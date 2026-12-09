from pathlib import Path
import argparse

import einops
import numpy as np
import torch
from torch.utils.data import DataLoader

import utils as ut
from data.dataloader import FlowLoader
from models.oclr import OCLR


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path(__file__).resolve().parent
from project_paths import PROJECT_DIR, DATA_ROOT, RAFT_CHECKPOINT

SEGTRACK_ROOT = (
    DATA_ROOT
    / "SegTrackv2_OCLR"
)

IMAGE_DIR = (
    SEGTRACK_ROOT
    / "JPEGImages"
)

ANNOTATION_DIR = (
    SEGTRACK_ROOT
    / "Annotations"
)

FLOW_DIR = (
    SEGTRACK_ROOT
    / "Flows_gap1"
)


# ============================================================
# OCLR SegTrack settings
# ============================================================

SEQUENCES = [
    "drift",
    "birdfall",
    "girl",
    "cheetah",
    "worm",
    "parachute",
    "monkeydog",
    "hummingbird",
    "soldier",
    "bmx",
    "frog",
    "penguin",
    "monkey",
    "bird_of_paradise",
]

RESOLUTION = (128, 224)

FRAMES = 30

QUERIES = 3

PAIR_LIST = [1, -1]

IN_CHANNELS = 4

OUT_CHANNELS = 3


# ============================================================
# Dataset
# ============================================================

def make_dataset():

    data_dir = [
        str(FLOW_DIR),
        str(IMAGE_DIR),
        str(ANNOTATION_DIR),
    ]

    dataset = FlowLoader(
        data_dir=data_dir,
        resolution=RESOLUTION,
        pair_list=PAIR_LIST,
        data_seq=SEQUENCES,
        dataset="Segtrack",
        train=False,
        out_channels=OUT_CHANNELS,
        gt_res=None,
        frames=FRAMES,
        amodal=False,
    )

    return dataset


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    loader,
    model,
    device,
):

    model.eval()

    avgmeter = ut.AverageMeter()

    print("\n --> running SegTrack inference")

    for idx, sample in enumerate(
        loader
    ):

        if idx % 10 == 0:
            print(
                f" - evaluating iteration "
                f"{idx}"
            )

        flow, gt_am, meta = sample

        meta = np.array(meta)

        categories = (
            meta[0, 0, :]
        )

        indices = (
            meta[:, 1, :]
        )

        gt_am = (
            gt_am.float()
            .to(device)
        )

        # Same modal-GT reconstruction
        # used by the official eval.py.
        gt_m = ut.find_recon_mask(
            gt_am,
            torch.from_numpy(
                np.arange(
                    gt_am.size()[2]
                )
            ).long(),
        ).detach()

        flow = (
            flow.float()
            .to(device)
        )

        flow = einops.rearrange(
            flow,
            "b t g c h w "
            "-> b t (g c) h w",
        )

        (
            mask_am_raw,
            order_raw,
        ) = model(flow)

        mask_am = (
            mask_am_raw.sigmoid()
        )

        mask_m = (
            ut.amodal_to_modal_hard(
                mask_am,
                order_raw,
            )
        )

        # ----------------------------------------------------
        # This is exactly the SegTrack behavior
        # in the repo's eval.py:
        #
        # merge all predicted object queries
        # into one binary foreground mask.
        # ----------------------------------------------------

        mask_m[:, :, 0] = torch.clamp(
            torch.sum(
                mask_m,
                dim=2,
            ),
            0.0,
            1.0,
        )

        mask_m[:, :, 1:] = (
            0
            * mask_m[:, :, 1:]
        )

        for batch_index in range(
            mask_m.size()[0]
        ):

            category = (
                categories[
                    batch_index
                ]
            )

            index = (
                indices[
                    :,
                    batch_index
                ]
            )

            filenames = (
                index.tolist()
            )

            iou_am = (
                ut.hungarian_iou(
                    mask_am[
                        batch_index
                    ],
                    gt_am[
                        batch_index
                    ],
                )
            )

            iou_m = (
                ut.hungarian_iou(
                    mask_m[
                        batch_index
                    ],
                    gt_m[
                        batch_index
                    ],
                )
            )

            for (
                frame_index,
                filename,
            ) in enumerate(
                filenames
            ):

                avgmeter.update(
                    "iou_am",
                    category,
                    filename,
                    iou_am[
                        frame_index
                    ],
                )

                avgmeter.update(
                    "iou_m",
                    category,
                    filename,
                    iou_m[
                        frame_index
                    ],
                )

    (
        mean_iou_m,
        mean_iou_am,
    ) = avgmeter.summary(
        "Segtrack"
    )

    return (
        mean_iou_m,
        mean_iou_am,
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--label",
        type=str,
        default="model",
    )

    args = parser.parse_args()

    checkpoint_path = Path(
        args.checkpoint
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    print("=" * 72)

    print(
        "OCLR SEGTRACK v2 "
        "LOCAL EVALUATION"
    )

    print("=" * 72)

    print(
        f"Model label: "
        f"{args.label}"
    )

    print(
        f"Checkpoint: "
        f"{checkpoint_path}"
    )

    print(
        f"Dataset: "
        f"{SEGTRACK_ROOT}"
    )

    print(
        f"Sequences: "
        f"{len(SEQUENCES)}"
    )

    print(
        f"Frames/window: "
        f"{FRAMES}"
    )

    print(
        f"Resolution: "
        f"{RESOLUTION[0]}x"
        f"{RESOLUTION[1]}"
    )

    print(
        f"Flow gaps: "
        f"{PAIR_LIST}"
    )

    print("=" * 72)

    # --------------------------------------------------------
    # Dataset integrity check
    # --------------------------------------------------------

    for sequence in SEQUENCES:

        image_folder = (
            IMAGE_DIR
            / sequence
        )

        annotation_folder = (
            ANNOTATION_DIR
            / sequence
        )

        forward_folder = (
            SEGTRACK_ROOT
            / "Flows_gap1"
            / sequence
        )

        backward_folder = (
            SEGTRACK_ROOT
            / "Flows_gap-1"
            / sequence
        )

        images = len(
            list(
                image_folder.glob(
                    "*.jpg"
                )
            )
        )

        annotations = len(
            list(
                annotation_folder.glob(
                    "*.png"
                )
            )
        )

        forward = len(
            list(
                forward_folder.glob(
                    "*.flo"
                )
            )
        )

        backward = len(
            list(
                backward_folder.glob(
                    "*.flo"
                )
            )
        )

        expected_flows = (
            images - 1
        )

        if images != annotations:
            raise RuntimeError(
                f"{sequence}: "
                f"RGB={images}, "
                f"GT={annotations}"
            )

        if (
            forward
            != expected_flows
        ):
            raise RuntimeError(
                f"{sequence}: "
                f"forward flows "
                f"{forward}/"
                f"{expected_flows}"
            )

        if (
            backward
            != expected_flows
        ):
            raise RuntimeError(
                f"{sequence}: "
                f"backward flows "
                f"{backward}/"
                f"{expected_flows}"
            )

    print(
        "\nDataset integrity: PASSED"
    )

    # --------------------------------------------------------
    # Loader
    # --------------------------------------------------------

    dataset = make_dataset()

    print(
        f"Evaluation windows: "
        f"{len(dataset)}"
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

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

    model = OCLR(
        IN_CHANNELS,
        OUT_CHANNELS,
        num_query=QUERIES,
    )

    model.to(
        device
    )

    print(
        "\nLoading checkpoint..."
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    print(
        "Checkpoint loaded "
        "successfully."
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    (
        mean_modal,
        mean_amodal,
    ) = evaluate(
        loader,
        model,
        device,
    )

    print("")
    print("=" * 72)

    print(
        f"FINAL SEGTRACK RESULT "
        f"— {args.label}"
    )

    print(
        f"Modal IoU: "
        f"{mean_modal:.5f}"
    )

    print(
        f"Amodal IoU: "
        f"{mean_amodal:.5f}"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()