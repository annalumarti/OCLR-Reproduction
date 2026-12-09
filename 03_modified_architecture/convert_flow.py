"""Convert a directory tree of .flo fields to OCLR's 128×224 float32 format."""
import argparse
from pathlib import Path

import numpy as np

from data.data_utils import OCLR_FLOW_RESOLUTION, read_flow_field, resize_flow, write_flow


def convert_tree(source, output):
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise ValueError(f"Input directory does not exist: {source}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Choose a separate output directory outside the input tree.")

    files = sorted(path for path in source.rglob("*") if path.suffix.lower() == ".flo" and path.is_file())
    if not files:
        raise ValueError(f"No .flo files found under {source}")

    written = reused = 0
    for path in files:
        target = output / path.relative_to(source)
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"Input file points outside the input tree: {path}")
        if target.is_symlink() or target.parent.resolve() != target.parent:
            raise ValueError(f"Output path uses a directory or file link: {target}")

        flow = resize_flow(read_flow_field(path), OCLR_FLOW_RESOLUTION)
        if not np.isfinite(flow).all():
            raise ValueError(f"Resizing produced nonfinite flow in {path}")

        if target.exists():
            if not target.is_file() or not np.array_equal(read_flow_field(target), flow):
                raise ValueError(f"Output already exists and differs from the converted field: {target}")
            reused += 1
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        write_flow(target, flow)
        written += 1

    return written, reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Root of the original flow tree")
    parser.add_argument("--out", type=Path, required=True, help="Separate root for the converted flow tree")
    args = parser.parse_args()
    try:
        written, reused = convert_tree(args.source, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {written} compact .flo files and kept {reused} matching outputs in {args.out}.")


if __name__ == "__main__":
    main()
