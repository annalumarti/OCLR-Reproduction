from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


# ============================================================
# Paths
# ============================================================

FLOW_DIR = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(FLOW_DIR.parent))
from project_paths import PROJECT_DIR, DATA_ROOT, RAFT_CHECKPOINT

SYN_ROOT = (
    DATA_ROOT
    / "Synthetic"
)

from project_paths import RUN_DIR, MANIFEST_DIR

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "synthetic_subset_raft"
)

RUN_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_FILE = (
    RUN_DIR
    / "synthetic_raft_subset.log"
)


# ============================================================
# Synthetic subset jobs
#
# Train:
#   300 sequences
#   100 one-object
#   100 two-object
#   100 three-object
#
# Validation:
#   30 sequences
#   10 one-object
#   10 two-object
#   10 three-object
# ============================================================

JOBS = [
    {
        "name": "train",
        "dataset_root": (
            SYN_ROOT / "Syn-train"
        ),
        "manifest": (
            MANIFEST_DIR
            / "synthetic_train300.txt"
        ),
    },
    {
        "name": "val",
        "dataset_root": (
            SYN_ROOT / "Syn-val"
        ),
        "manifest": (
            MANIFEST_DIR
            / "synthetic_val30.txt"
        ),
    },
]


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


def read_manifest(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}"
        )

    sequences = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    return sequences


def count_flow_files(
    root,
    sequence,
):
    folder = (
        root / sequence
    )

    if not folder.is_dir():
        return 0

    return len(
        list(
            folder.glob("*.flo")
        )
    )


def clear_partial_flow(
    root,
    sequence,
):
    folder = (
        root / sequence
    )

    if not folder.is_dir():
        return

    for file in folder.glob(
        "*.flo"
    ):
        file.unlink()


# ============================================================
# Start
# ============================================================

log("=" * 72)

log(
    "SYNTHETIC SUBSET RAFT "
    "FLOW GENERATION STARTED"
)

log(
    f"Python: {sys.executable}"
)

log(
    f"Project: {PROJECT_DIR}"
)

log(
    f"Synthetic root: {SYN_ROOT}"
)

log("=" * 72)

overall_start = time.time()

total_sequences_requested = 0

for job in JOBS:
    sequences = read_manifest(
        job["manifest"]
    )

    total_sequences_requested += len(
        sequences
    )

    log(
        f"{job['name'].upper()} manifest: "
        f"{len(sequences)} sequences"
    )

log(
    f"TOTAL requested sequences: "
    f"{total_sequences_requested}"
)

log("=" * 72)


# ============================================================
# Process train, then validation
# ============================================================

global_sequence_index = 0

for job in JOBS:

    split_name = job["name"]

    dataset_root = (
        job["dataset_root"]
    )

    image_root = (
        dataset_root
        / "JPEGImages"
    )

    sequences = read_manifest(
        job["manifest"]
    )

    log("")
    log("-" * 72)

    log(
        f"STARTING SYNTHETIC "
        f"{split_name.upper()} SET"
    )

    log(
        f"Sequences: "
        f"{len(sequences)}"
    )

    log(
        f"Images: "
        f"{image_root}"
    )

    log("-" * 72)

    for local_index, sequence in enumerate(
        sequences,
        start=1,
    ):

        global_sequence_index += 1

        image_folder = (
            image_root
            / sequence
        )

        frames = sorted(
            image_folder.glob(
                "*.jpg"
            )
        )

        if len(frames) < 2:
            log(
                f"ERROR: {split_name}/"
                f"{sequence} has only "
                f"{len(frames)} frames."
            )

            sys.exit(2)

        expected_flows = (
            len(frames) - 1
        )

        log(
            f"[GLOBAL "
            f"{global_sequence_index}/"
            f"{total_sequences_requested}] "
            f"[{split_name.upper()} "
            f"{local_index}/"
            f"{len(sequences)}] "
            f"{sequence}: "
            f"{len(frames)} frames, "
            f"{expected_flows} flows "
            f"per direction"
        )

        directions = [
            (
                1,
                0,
                "forward",
            ),
            (
                -1,
                1,
                "backward",
            ),
        ]

        for (
            gap,
            reverse,
            direction_name,
        ) in directions:

            raw_root = (
                dataset_root
                / f"Flows_gap{gap}"
            )

            preview_root = (
                RESULTS_DIR
                / split_name
                / f"gap{gap}"
            )

            raw_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            preview_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            existing = count_flow_files(
                raw_root,
                sequence,
            )

            # ----------------------------------------
            # Already complete:
            # safely skip it.
            # ----------------------------------------

            if existing == expected_flows:
                log(
                    f"SKIP "
                    f"{split_name}/"
                    f"{sequence} "
                    f"{direction_name}: "
                    f"{existing}/"
                    f"{expected_flows} "
                    f"already complete"
                )

                continue

            # ----------------------------------------
            # Partial previous run:
            # clear only this incomplete direction.
            # ----------------------------------------

            if existing > 0:
                log(
                    f"PARTIAL "
                    f"{split_name}/"
                    f"{sequence} "
                    f"{direction_name}: "
                    f"{existing}/"
                    f"{expected_flows}. "
                    f"Clearing incomplete "
                    f"direction."
                )

                clear_partial_flow(
                    raw_root,
                    sequence,
                )

            log(
                f"START "
                f"{split_name}/"
                f"{sequence} "
                f"{direction_name}: "
                f"target "
                f"{expected_flows} flows"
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
                str(reverse),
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
                    f"ERROR: RAFT returned "
                    f"code "
                    f"{result.returncode} "
                    f"for "
                    f"{split_name}/"
                    f"{sequence} "
                    f"{direction_name}"
                )

                sys.exit(
                    result.returncode
                )

            produced = (
                count_flow_files(
                    raw_root,
                    sequence,
                )
            )

            if produced != expected_flows:
                log(
                    f"ERROR: "
                    f"{split_name}/"
                    f"{sequence} "
                    f"{direction_name} "
                    f"produced "
                    f"{produced}/"
                    f"{expected_flows} "
                    f"flows"
                )

                sys.exit(3)

            direction_seconds = (
                time.time()
                - direction_start
            )

            total_minutes = (
                time.time()
                - overall_start
            ) / 60.0

            log(
                f"DONE "
                f"{split_name}/"
                f"{sequence} "
                f"{direction_name}: "
                f"{produced}/"
                f"{expected_flows} "
                f"| direction "
                f"{direction_seconds:.1f}s "
                f"| total "
                f"{total_minutes:.1f} min"
            )

            # Small pause between jobs.
            # Much shorter than the DAVIS cooldown
            # because these clips are only 30 frames.
            time.sleep(2)


# ============================================================
# Final verification summary
# ============================================================

log("")
log("=" * 72)

log(
    "VERIFYING ALL REQUESTED "
    "SYNTHETIC FLOWS"
)

verification_failed = False

for job in JOBS:

    split_name = job["name"]

    dataset_root = (
        job["dataset_root"]
    )

    image_root = (
        dataset_root
        / "JPEGImages"
    )

    sequences = read_manifest(
        job["manifest"]
    )

    complete_count = 0

    for sequence in sequences:

        frame_count = len(
            list(
                (
                    image_root
                    / sequence
                ).glob("*.jpg")
            )
        )

        expected = (
            frame_count - 1
        )

        forward_count = (
            count_flow_files(
                dataset_root
                / "Flows_gap1",
                sequence,
            )
        )

        backward_count = (
            count_flow_files(
                dataset_root
                / "Flows_gap-1",
                sequence,
            )
        )

        if (
            forward_count
            == expected
            and backward_count
            == expected
        ):
            complete_count += 1

        else:
            verification_failed = True

            log(
                f"VERIFY ERROR "
                f"{split_name}/"
                f"{sequence}: "
                f"expected={expected}, "
                f"forward="
                f"{forward_count}, "
                f"backward="
                f"{backward_count}"
            )

    log(
        f"{split_name.upper()}: "
        f"{complete_count}/"
        f"{len(sequences)} "
        f"sequences complete"
    )


total_hours = (
    time.time()
    - overall_start
) / 3600.0

log("=" * 72)

if verification_failed:
    log(
        "SYNTHETIC RAFT JOB "
        "FINISHED WITH "
        "VERIFICATION ERRORS"
    )

    sys.exit(4)

else:
    log(
        "ALL REQUESTED "
        "SYNTHETIC RAFT FLOWS "
        "COMPLETE"
    )

    log(
        f"Total runtime: "
        f"{total_hours:.2f} hours"
    )

log("=" * 72)