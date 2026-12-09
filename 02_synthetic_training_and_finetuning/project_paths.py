"""Central path configuration for the OCLR reproduction project."""

import os
from pathlib import Path


# Repository location
REPO_DIR = Path(__file__).resolve().parent


def get_path(variable, default):
    """Return an environment-configured path or its default."""
    return Path(
        os.environ.get(variable, str(default))
    ).expanduser().resolve()


# Project directories
PROJECT_DIR = get_path("OCLR_PROJECT_ROOT", REPO_DIR)

DATA_ROOT = get_path(
    "OCLR_DATA_ROOT", PROJECT_DIR / "datasets"
)

CHECKPOINT_DIR = get_path(
    "OCLR_CHECKPOINT_DIR", PROJECT_DIR / "checkpoints"
)

RUN_DIR = get_path(
    "OCLR_RUN_DIR", PROJECT_DIR / 'new_runs'
)

RESULTS_DIR = get_path(
    "OCLR_RESULTS_DIR", PROJECT_DIR / "results"
)


# Dataset locations
DAVIS_IMAGE_ROOT = (
    DATA_ROOT / "DAVIS2017" / "DAVIS" / "JPEGImages" / "480p"
)

DAVIS_MASK_ROOT = (
    DATA_ROOT / "DAVIS17motion" / "Annotations" / "480p"
)

SYN_ROOT = DATA_ROOT / "Synthetic"

SYN_TRAIN_ROOT = SYN_ROOT / "Syn-train"
SYN_VAL_ROOT = SYN_ROOT / "Syn-val"


# Optical flow locations
FLOW_FORWARD_ROOT = DATA_ROOT / "Flows_gap1"
FLOW_BACKWARD_ROOT = DATA_ROOT / "Flows_gap-1"


# Model checkpoints
OFFICIAL_CHECKPOINT = (
    CHECKPOINT_DIR
    / "official_pretrained"
    / "OCLR_flow_only_ckpt.pth"
)

SYNTHETIC_CHECKPOINT = (
    CHECKPOINT_DIR
    / "synthetic_subset_from_scratch"
    / "best_modal.pth"
)

RAFT_CHECKPOINT = get_path(
    "OCLR_RAFT_CHECKPOINT", REPO_DIR / "flow" / "raft-things.pth"
)
MANIFEST_DIR = REPO_DIR / 'archived_runs'
