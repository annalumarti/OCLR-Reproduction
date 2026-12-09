from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


# ============================================================
# Paths
# ============================================================

REPO_DIR = Path(__file__).resolve().parent
FLOW_DIR = REPO_DIR / "flow"
from project_paths import PROJECT_DIR, DATA_ROOT, RAFT_CHECKPOINT

DATASET_ROOT = (
    DATA_ROOT
    / "SegTrackv2_OCLR"
)

IMAGE_ROOT = (
    DATASET_ROOT
    / "JPEGImages"
)

FORWARD_ROOT = (
    DATASET_ROOT
    / "Flows_gap1"
)

BACKWARD_ROOT = (
    DATASET_ROOT
    / "Flows_gap-1"
)

RESULTS_ROOT = (
    PROJECT_DIR
    / "results"
    / "segtrack_raft"
)

from project_paths import RUN_DIR

LOG_FILE = (
    RUN_DIR
    / "segtrack_raft.log"
)

RUN_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

FORWARD_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

BACKWARD_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Same 14 sequences used by OCLR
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


# ============================================================
# Helpers
# ============================================================

def log(message):
    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    line = (
        f"[{timestamp}] {message}"
    )

    print(
        line,
        flush=True,
    )

    with LOG_FILE.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            line + "\n"
        )


def count_flows(
    root,
    sequence,
):
    folder = (
        root
        / sequence
    )

    if not folder.is_dir():
        return 0

    return len(
        list(
            folder.glob("*.flo")
        )
    )


def clear_partial(
    root,
    sequence,
):
    folder = (
        root
        / sequence
    )

    if not folder.is_dir():
        return

    for file in folder.glob(
        "*.flo"
    ):
        file.unlink()


# ============================================================
# Sanity checks
# ============================================================

if not IMAGE_ROOT.is_dir():
    raise FileNotFoundError(
        f"Missing image root: "
        f"{IMAGE_ROOT}"
    )

RAFT_MODEL = (
    RAFT_CHECKPOINT
)

if not RAFT_MODEL.is_file():
    raise FileNotFoundError(
        f"Missing RAFT checkpoint: "
        f"{RAFT_MODEL}"
    )


# ============================================================
# Start
# ============================================================

log("=" * 72)

log(
    "SEGTRACK v2 RAFT "
    "FLOW GENERATION STARTED"
)

log(
    f"Python: {sys.executable}"
)

log(
    f"Dataset: {DATASET_ROOT}"
)

log(
    f"Sequences: {len(SEQUENCES)}"
)

log("=" * 72)

overall_start = (
    time.time()
)

total_frames = 0
total_expected_per_direction = 0

for sequence in SEQUENCES:

    frames = sorted(
        (
            IMAGE_ROOT
            / sequence
        ).glob("*.jpg")
    )

    if len(frames) < 2:
        raise RuntimeError(
            f"{sequence}: only "
            f"{len(frames)} frames"
        )

    total_frames += len(
        frames
    )

    total_expected_per_direction += (
        len(frames) - 1
    )

log(
    f"Total RGB frames: "
    f"{total_frames}"
)

log(
    "Expected flows per direction: "
    f"{total_expected_per_direction}"
)

log(
    "Expected total forward+backward: "
    f"{2 * total_expected_per_direction}"
)

log("=" * 72)


# ============================================================
# Process sequences
# ============================================================

for seq_index, sequence in enumerate(
    SEQUENCES,
    start=1,
):

    image_folder = (
        IMAGE_ROOT
        / sequence
    )

    frames = sorted(
        image_folder.glob(
            "*.jpg"
        )
    )

    expected = (
        len(frames) - 1
    )

    log("")
    log("-" * 72)

    log(
        f"[{seq_index}/"
        f"{len(SEQUENCES)}] "
        f"{sequence}: "
        f"{len(frames)} frames, "
        f"{expected} flows "
        f"per direction"
    )

    log("-" * 72)

    directions = [
        {
            "name": "forward",
            "reverse": "0",
            "raw_root": FORWARD_ROOT,
            "preview_root": (
                RESULTS_ROOT
                / "gap1"
            ),
        },
        {
            "name": "backward",
            "reverse": "1",
            "raw_root": BACKWARD_ROOT,
            "preview_root": (
                RESULTS_ROOT
                / "gap-1"
            ),
        },
    ]

    for direction in directions:

        name = (
            direction["name"]
        )

        raw_root = (
            direction["raw_root"]
        )

        preview_root = (
            direction[
                "preview_root"
            ]
        )

        preview_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        existing = (
            count_flows(
                raw_root,
                sequence,
            )
        )

        # ----------------------------------------------------
        # Already complete: skip.
        # ----------------------------------------------------

        if existing == expected:

            log(
                f"SKIP {sequence} "
                f"{name}: "
                f"{existing}/"
                f"{expected} complete"
            )

            continue

        # ----------------------------------------------------
        # Partial old run: clear only this direction.
        # ----------------------------------------------------

        if existing > 0:

            log(
                f"PARTIAL {sequence} "
                f"{name}: "
                f"{existing}/"
                f"{expected}. "
                f"Clearing partial "
                f"files."
            )

            clear_partial(
                raw_root,
                sequence,
            )

        log(
            f"START {sequence} "
            f"{name}: "
            f"target {expected}"
        )

        direction_start = (
            time.time()
        )

        command = [
            sys.executable,
            "predict.py",
            "--model",
            str(RAFT_CHECKPOINT),
            "--path",
            str(image_folder),
            "--gap",
            "1",
            "--reverse",
            direction["reverse"],
            "--batch_size",
            "1",
            "--mixed_precision",
            "--outroot",
            str(preview_root),
            "--raw_outroot",
            str(raw_root),
        ]

        result = subprocess.run(
            command,
            cwd=FLOW_DIR,
        )

        if result.returncode != 0:

            log(
                f"ERROR: RAFT "
                f"returned code "
                f"{result.returncode} "
                f"for {sequence} "
                f"{name}"
            )

            sys.exit(
                result.returncode
            )

        produced = (
            count_flows(
                raw_root,
                sequence,
            )
        )

        if produced != expected:

            log(
                f"ERROR: "
                f"{sequence} "
                f"{name} produced "
                f"{produced}/"
                f"{expected}"
            )

            sys.exit(3)

        elapsed = (
            time.time()
            - direction_start
        )

        total_minutes = (
            time.time()
            - overall_start
        ) / 60.0

        log(
            f"DONE {sequence} "
            f"{name}: "
            f"{produced}/"
            f"{expected} "
            f"| direction "
            f"{elapsed:.1f}s "
            f"| total "
            f"{total_minutes:.1f} min"
        )

        # Small break between GPU jobs.
        time.sleep(1)


# ============================================================
# Final verification
# ============================================================

log("")
log("=" * 72)

log(
    "VERIFYING ALL SEGTRACK FLOWS"
)

complete_sequences = 0
verification_failed = False

for sequence in SEQUENCES:

    frame_count = len(
        list(
            (
                IMAGE_ROOT
                / sequence
            ).glob("*.jpg")
        )
    )

    expected = (
        frame_count - 1
    )

    forward_count = (
        count_flows(
            FORWARD_ROOT,
            sequence,
        )
    )

    backward_count = (
        count_flows(
            BACKWARD_ROOT,
            sequence,
        )
    )

    if (
        forward_count == expected
        and backward_count == expected
    ):

        complete_sequences += 1

        log(
            f"OK {sequence}: "
            f"forward="
            f"{forward_count}, "
            f"backward="
            f"{backward_count}"
        )

    else:

        verification_failed = True

        log(
            f"ERROR {sequence}: "
            f"expected={expected}, "
            f"forward="
            f"{forward_count}, "
            f"backward="
            f"{backward_count}"
        )


total_minutes = (
    time.time()
    - overall_start
) / 60.0

log("=" * 72)

log(
    f"Complete sequences: "
    f"{complete_sequences}/"
    f"{len(SEQUENCES)}"
)

if verification_failed:

    log(
        "SEGTRACK RAFT JOB "
        "FINISHED WITH "
        "VERIFICATION ERRORS"
    )

    sys.exit(4)

else:

    log(
        "ALL SEGTRACK RAFT "
        "FLOWS COMPLETE"
    )

    log(
        f"Total runtime: "
        f"{total_minutes:.1f} minutes"
    )

log("=" * 72)