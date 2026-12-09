"""Adapters for the OCLR Syn release and DAVIS 2016 480p directory layouts."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.data_utils import OCLR_FLOW_RESOLUTION as RESOLUTION, readAmodalSeg, resize_flow
from utils import find_recon_mask

DAVIS_VAL = """dog cows goat camel libby parkour soapbox blackswan bmx-trees
kite-surf car-shadow breakdance dance-twirl scooter-black drift-chicane
motocross-jump horsejump-high drift-straight car-roundabout paragliding-launch""".split()


def read_flow(path):
    # Same bilinear resampling and displacement scaling as upstream readFlow.
    with path.open("rb") as stream:
        if stream.read(4) != b"PIEH":
            raise ValueError(f"Invalid .flo header in {path}")
        width, height = np.fromfile(stream, dtype="<i4", count=2)
        values = np.fromfile(stream, dtype="<f4")
    flow = values.reshape(height, width, 2)
    return resize_flow(flow, RESOLUTION).transpose(2, 0, 1)


class Clips(Dataset):
    def __init__(self, root, frames, davis=False, sequences=None):
        self.root = Path(root)
        self.davis = davis
        images = self.root / ("JPEGImages/480p" if davis else "JPEGImages")
        if sequences is None:
            sequences = DAVIS_VAL if davis else sorted(p.name for p in images.iterdir() if p.is_dir())
        if not sequences or len(set(sequences)) != len(sequences) or frames < 1:
            raise ValueError("Expected unique sequences and a positive clip length")
        self.clips = []
        for seq in sequences:
            names = [p.stem for p in sorted((images / seq).glob("*.jpg"))]
            if not names:
                raise FileNotFoundError(f"No JPEG frames for {seq} under {images}")
            if not davis and seq[0] not in "123":
                raise ValueError(f"Expected Syn sequence prefix giving 1–3 layers: {seq}")
            for start in range(0, len(names), frames):
                stop = min(start + frames, len(names))
                # Use preceding context for a short tail. Score only new frames.
                first = max(0, stop - frames)
                self.clips.append((seq, names[first:stop], start - first, names[0], names[-1]))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        seq, names, skip, first, last = self.clips[index]
        flows, labels = [], []
        for name in names:
            pair = []
            for gap in (1, -1):
                path = self.root / f"Flows_gap{gap}" / seq / (name + ".flo")
                if path.exists():
                    field = read_flow(path)
                elif (gap == 1 and name == last) or (gap == -1 and name == first):
                    other = self.root / f"Flows_gap{-gap}" / seq / path.name
                    field = -read_flow(other)
                else:
                    raise FileNotFoundError(path)
                pair.append(field)
            flows.append(np.concatenate(pair))
            if self.davis:
                path = self.root / "Annotations/480p" / seq / (name + ".png")
                with Image.open(path) as image:
                    # DAVIS 2016 binary masks may be indexed or grayscale.
                    labels.append((np.asarray(image.convert("L")) > 0)[None])
            else:
                path = self.root / "AmodalAnnotations" / seq / (name + ".png")
                labels.append(readAmodalSeg(str(path), RESOLUTION, out_channels=3))
        return torch.from_numpy(np.stack(flows)), torch.from_numpy(np.stack(labels)), seq, names, skip


def synthetic_foreground(layers):
    order = torch.arange(layers.size(2), device=layers.device)
    visible = find_recon_mask(layers.float(), order)
    return visible.any(dim=2, keepdim=True).float()
