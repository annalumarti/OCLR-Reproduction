"""Train and compare foreground segmentation on the OCLR synthetic sets and DAVIS 2016."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from foreground_data import Clips, synthetic_foreground
from models.foreground import ForegroundCNN
from models.oclr import OCLR
from utils import amodal_to_modal_hard

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def score(model, loader, oclr=False, prediction_dir=None):
    model.eval()
    videos = defaultdict(list)
    frame_scores = defaultdict(dict)
    seconds, processed = 0.0, 0
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for flow, labels, sequences, names, skip in loader:
        flow = flow.to(DEVICE)
        synchronize()
        start = time.perf_counter()
        if oclr:
            logits, order = model(flow)
            masks = amodal_to_modal_hard(logits.sigmoid(), order).any(dim=2, keepdim=True)
        else:
            logits = model(flow)
            masks = logits.sigmoid() > 0.5
        synchronize()
        seconds += time.perf_counter() - start
        if not torch.isfinite(logits).all() or (oclr and not torch.isfinite(order).all()):
            raise FloatingPointError("Nonfinite model prediction")
        processed += flow.shape[1]
        labels = labels.to(DEVICE)
        target = labels.bool() if loader.dataset.davis else synthetic_foreground(labels).bool()
        start_frame = int(skip.item())
        predicted = F.interpolate(masks[0, start_frame:].float(), target.shape[-2:], mode="nearest").bool()
        target = target[0, start_frame:]
        intersection = (predicted & target).sum(dim=(1, 2, 3))
        union = (predicted | target).sum(dim=(1, 2, 3))
        values = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
        sequence = sequences[0]
        frame_values = values.tolist()
        videos[sequence].extend(frame_values)
        if prediction_dir is not None:
            directory = prediction_dir / sequence
            directory.mkdir(parents=True, exist_ok=True)
            masks_uint8 = predicted[:, 0].byte().cpu().numpy() * 255
            for (name,), mask, iou in zip(names[start_frame:], masks_uint8, frame_values):
                Image.fromarray(mask).save(directory / f"{name}.png")
                frame_scores[sequence][name] = iou
    per_video = {seq: {"frames": len(scores), "iou": mean(scores)} for seq, scores in videos.items()}
    result = dict(mean_video_iou=mean(v["iou"] for v in per_video.values()), videos=per_video,
                parameters=sum(p.numel() for p in model.parameters()),
                inference_seconds=seconds, processed_frames=processed,
                peak_cuda_MiB=torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None)
    if prediction_dir is not None:
        result["frame_iou"] = dict(frame_scores)
    return result


def train(args):
    torch.manual_seed(args.seed)
    train_names = args.train_sequences.read_text().split() if args.train_sequences else None
    val_names = args.val_sequences.read_text().split() if args.val_sequences else None
    train_data = Clips(args.train_root, 1, sequences=train_names)
    val_data = Clips(args.val_root, 1, sequences=val_names)
    if args.train_root.resolve() == args.val_root.resolve():
        raise ValueError("Supply separate synthetic train and validation roots")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_data, batch_size=1, num_workers=args.workers)
    model = ForegroundCNN(features=args.features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "best.pt").exists():
        raise FileExistsError(f"Choose a new run directory; {args.out}/best.pt exists")
    best, history = -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        start = time.perf_counter()
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for flow, layers, *_ in train_loader:
            target = synthetic_foreground(layers.to(DEVICE))
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(flow.to(DEVICE)), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(flow)
            count += len(flow)
        synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()/2**20 if DEVICE == "cuda" else None
        val = score(model, val_loader)["mean_video_iou"]
        row = dict(epoch=epoch, train_bce=total_loss/count, val_iou=val, train_seconds=elapsed,
                   train_frames=count, steps=len(train_loader), peak_cuda_MiB=peak)
        history.append(row)
        print(row, flush=True)
        if val > best:
            best = val
            temp = args.out / "best.pt.tmp"
            torch.save(dict(model_state_dict=model.state_dict(), features=args.features, epoch=epoch), temp)
            temp.replace(args.out / "best.pt")
        save_json(args.out / "training.json", dict(settings=vars_as_strings(args), device=DEVICE, epochs=history))


def vars_as_strings(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def compare(args):
    sequences = args.sequences.read_text().split() if args.sequences else None
    davis = args.davis_root is not None
    root = args.davis_root if davis else args.syn_root
    loader = DataLoader(Clips(root, args.frames, davis=davis, sequences=sequences),
                        batch_size=1, num_workers=args.workers)
    results = dict(settings=vars_as_strings(args), device=DEVICE,
                   threads=torch.get_num_threads(), threshold=0.5)
    for name, path in (("cnn", args.cnn), ("oclr", args.oclr)):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if name == "cnn":
            # Colab's resume files keep the width in config and the current weights at the top level.
            features = ckpt["features"] if "features" in ckpt else ckpt["config"]["features"]
            model = ForegroundCNN(features=features)
        else:
            model = OCLR(4, 3, num_query=3)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        metadata = {key: ckpt[key] for key in ("epoch", "features", "val_iou") if name == "cnn" and key in ckpt}
        del ckpt
        prediction_dir = args.predictions / name if args.predictions is not None else None
        results[name] = score(model.to(DEVICE), loader, oclr=name == "oclr", prediction_dir=prediction_dir)
        if metadata:
            results[name]["checkpoint_metadata"] = metadata
        print(name, results[name]["mean_video_iou"], flush=True)
        del model
    results["cnn_minus_oclr_iou"] = results["cnn"]["mean_video_iou"] - results["oclr"]["mean_video_iou"]
    save_json(args.out, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tr = commands.add_parser("train")
    for key in ("train-root", "val-root", "out"):
        tr.add_argument("--" + key, type=Path, required=True)
    tr.add_argument("--train-sequences", type=Path)
    tr.add_argument("--val-sequences", type=Path)
    tr.add_argument("--epochs", type=int, default=5)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--features", type=int, default=16)
    tr.add_argument("--lr", type=float, default=0.001)
    tr.add_argument("--seed", type=int, default=0)
    ev = commands.add_parser("compare")
    datasets = ev.add_mutually_exclusive_group(required=True)
    datasets.add_argument("--davis-root", type=Path, help="DAVIS 2016 root")
    datasets.add_argument("--syn-root", type=Path, help="Synthetic validation root")
    for key in ("cnn", "oclr", "out"):
        ev.add_argument("--" + key, type=Path, required=True)
    ev.add_argument("--frames", type=int, default=30)
    ev.add_argument("--sequences", type=Path, help="Optional list of sequence names, one per line")
    ev.add_argument("--predictions", type=Path, help="Export both models' scored binary masks and per-frame IoU")
    ev.add_argument("--threads", type=int, help="Set PyTorch CPU threads, e.g. 12 for the DAVIS pilot")
    for cmd in (tr, ev):
        cmd.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        if min(args.epochs, args.batch_size, args.features, args.lr) <= 0:
            parser.error("epochs, batch size, features and learning rate must be positive")
        train(args)
    else:
        if args.threads is not None:
            if args.threads < 1:
                parser.error("threads must be positive")
            torch.set_num_threads(args.threads)
        compare(args)


if __name__ == "__main__":
    main()
