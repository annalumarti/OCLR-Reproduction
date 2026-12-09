import sys
import argparse
import subprocess
from pathlib import Path

FLOW_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FLOW_DIR.parent))

from project_paths import (
    DATA_ROOT,
    DAVIS_IMAGE_ROOT,
    RAFT_CHECKPOINT,
    RESULTS_DIR,
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate DAVIS optical flows using RAFT."
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if not DAVIS_IMAGE_ROOT.is_dir():
        raise FileNotFoundError(DAVIS_IMAGE_ROOT)

    if not RAFT_CHECKPOINT.is_file():
        raise FileNotFoundError(RAFT_CHECKPOINT)

    folders = sorted(
        p for p in DAVIS_IMAGE_ROOT.iterdir()
        if p.is_dir()
    )

    gap = 1

    for reverse in (0, 1):

        signed_gap = -gap if reverse else gap

        raw_outroot = (
            DATA_ROOT / f"Flows_gap{signed_gap}"
        )

        outroot = (
            RESULTS_DIR
            / "visualizations"
            / f"FlowImages_gap{signed_gap}"
        )

        raw_outroot.mkdir(
            parents=True, exist_ok=True
        )

        outroot.mkdir(
            parents=True, exist_ok=True
        )

        for folder in folders:

            print(
                f"Processing {folder.name}, "
                f"gap {signed_gap}"
            )

            command = [
                sys.executable,
                str(FLOW_DIR / "predict.py"),
                "--gap", str(gap),
                "--mode", str(RAFT_CHECKPOINT),
                "--path", str(folder),
                "--batch_size", str(args.batch_size),
                "--outroot", str(outroot),
                "--reverse", str(reverse),
                "--raw_outroot", str(raw_outroot),
            ]

            subprocess.run(
                command,
                cwd=FLOW_DIR,
                check=True,
            )

    print("RAFT optical flow generation complete.")


if __name__ == "__main__":
    main()   
