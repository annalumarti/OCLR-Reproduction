"""Estimate bidirectional RAFT flow at 480p and cache 128×224 vector fields."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.data_utils import FLOW_BYTES, FLOW_HEADER, OCLR_FLOW_RESOLUTION, resize_flow, write_flow

RAFT_HEIGHT = 480


def frame(path, device):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.height != RAFT_HEIGHT:
            width = round(rgb.width * RAFT_HEIGHT / rgb.height)
            rgb = rgb.resize((width, RAFT_HEIGHT), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float().to(device)


def is_cached(path):
    if not path.is_file() or path.stat().st_size != FLOW_BYTES:
        return False
    with path.open("rb") as stream:
        return stream.read(len(FLOW_HEADER)) == FLOW_HEADER


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path, help="OCLR_model checkout")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--davis", action="store_true", help="Use JPEGImages/480p")
    parser.add_argument("--sequences", type=Path, help="Optional sequence names, one per line")
    args = parser.parse_args()
    raft_dir = args.upstream.resolve() / "flow"
    sys.path.insert(0, str(raft_dir / "core"))
    from raft import RAFT
    from utils.utils import InputPadder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RAFT(argparse.Namespace(small=False, mixed_precision=False, alternate_corr=False))
    weights = torch.load(raft_dir / "raft-things.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})
    model.to(device).eval()
    images = args.root / ("JPEGImages/480p" if args.davis else "JPEGImages")
    sequences = args.sequences.read_text().split() if args.sequences else sorted(p.name for p in images.iterdir() if p.is_dir())
    for seq in sequences:
        paths = sorted((images / seq).glob("*.jpg"))
        if len(paths) < 2:
            raise ValueError(f"Need at least two frames for flow in {images / seq}")
        for gap in (1, -1):
            dest = args.root / f"Flows_gap{gap}" / seq
            dest.mkdir(parents=True, exist_ok=True)
            pairs = zip(paths[:-1], paths[1:]) if gap == 1 else zip(paths[1:], paths[:-1])
            for source, neighbor in pairs:
                output = dest / (source.stem + ".flo")
                if is_cached(output):
                    continue
                first, second = frame(source, device), frame(neighbor, device)
                if first.shape != second.shape:
                    raise ValueError(f"Frames have different sizes at 480p: {source} and {neighbor}")
                pad = InputPadder(first.shape)
                _, field = model(*pad.pad(first, second), iters=20, test_mode=True)
                field = pad.unpad(field)[0].permute(1, 2, 0).cpu().numpy()
                flow = resize_flow(field, OCLR_FLOW_RESOLUTION)
                if not np.isfinite(flow).all():
                    raise ValueError(f"Nonfinite flow for {source}")
                write_flow(output, flow)
        print(seq, flush=True)


if __name__ == "__main__":
    main()
