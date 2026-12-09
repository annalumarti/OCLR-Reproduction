from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
FLOW_DIR = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(FLOW_DIR.parent))
from project_paths import PROJECT_DIR, DATA_ROOT, RAFT_CHECKPOINT

IMAGE_ROOT = (
    DATA_ROOT
    / "DAVIS2017"
    / "DAVIS"
    / "JPEGImages"
    / "480p"
)

from project_paths import RUN_DIR, MANIFEST_DIR
RESULTS_DIR = PROJECT_DIR / "results" / "raft_labeled20"

RUN_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = RUN_DIR / "raft_labeled20.log"

# ------------------------------------------------------------
# Our 20 labeled TRAINING sequences
#
# Validation remains:
# bike-packing, blackswan, car-roundabout, judo, pigs
#
# Final test remains:
# bmx-trees, camel, dogs-jump, drift-chicane, loading
#
# Those 10 already have forward/backward RAFT flows.
# ------------------------------------------------------------
SEQUENCES = [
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


def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"

    print(line, flush=True)

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def count_flow_files(root, sequence):
    folder = root / sequence

    if not folder.is_dir():
        return 0

    return len(list(folder.glob("*.flo")))


def clear_partial_flow(root, sequence):
    folder = root / sequence

    if not folder.is_dir():
        return

    for file in folder.glob("*.flo"):
        file.unlink()


log("=" * 60)
log("RAFT labeled-20 flow-generation job started")
log(f"Python: {sys.executable}")
log(f"Project: {PROJECT_DIR}")
log(f"Images: {IMAGE_ROOT}")
log(f"Sequences requested: {len(SEQUENCES)}")
log("=" * 60)

start_time = time.time()

for sequence_index, sequence in enumerate(SEQUENCES, start=1):

    image_folder = IMAGE_ROOT / sequence
    frames = sorted(image_folder.glob("*.jpg"))

    if len(frames) < 2:
        log(
            f"ERROR: {sequence} has only {len(frames)} RGB frames. "
            "Stopping."
        )
        sys.exit(2)

    expected_flows = len(frames) - 1

    log(
        f"[{sequence_index}/{len(SEQUENCES)}] "
        f"{sequence}: {len(frames)} frames, "
        f"{expected_flows} flows expected per direction"
    )

    directions = [
        (1, 0, "forward"),
        (-1, 1, "backward"),
    ]

    for gap, reverse, direction_name in directions:

        raw_root = DATA_ROOT / f"Flows_gap{gap}"
        preview_root = RESULTS_DIR / f"gap{gap}"

        raw_root.mkdir(parents=True, exist_ok=True)
        preview_root.mkdir(parents=True, exist_ok=True)

        existing = count_flow_files(raw_root, sequence)

        # If this direction is already complete, do not recompute it.
        if existing == expected_flows:
            log(
                f"SKIP {sequence} {direction_name}: "
                f"{existing}/{expected_flows} already complete"
            )
            continue

        # If a previous run stopped halfway through this video,
        # clear only this incomplete direction and regenerate it.
        if existing > 0:
            log(
                f"PARTIAL {sequence} {direction_name}: "
                f"{existing}/{expected_flows}. "
                "Clearing incomplete files and restarting this direction."
            )
            clear_partial_flow(raw_root, sequence)

        log(
            f"START {sequence} {direction_name}: "
            f"target {expected_flows} flows"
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
                f"ERROR: RAFT returned code {result.returncode} "
                f"for {sequence} {direction_name}"
            )
            sys.exit(result.returncode)

        produced = count_flow_files(raw_root, sequence)

        if produced != expected_flows:
            log(
                f"ERROR: {sequence} {direction_name} produced "
                f"{produced}/{expected_flows} flows"
            )
            sys.exit(3)

        elapsed_minutes = (time.time() - start_time) / 60.0

        log(
            f"DONE {sequence} {direction_name}: "
            f"{produced}/{expected_flows} "
            f"| total elapsed {elapsed_minutes:.1f} min"
        )

        # Give the laptop a brief cooldown between RAFT jobs.
        time.sleep(10)

total_minutes = (time.time() - start_time) / 60.0

log("=" * 60)
log(
    f"ALL 20 LABELED TRAINING SEQUENCES COMPLETE "
    f"in {total_minutes:.1f} minutes"
)
log("=" * 60)