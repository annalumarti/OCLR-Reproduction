"""Package the paper's training split or the 30-sequence benchmark for Colab."""
import argparse
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile


PROJECT = Path(__file__).resolve().parent
FLOW_HEADER = struct.pack("<4sii", b"PIEH", 224, 128)
FLOW_BYTES = len(FLOW_HEADER) + 128 * 224 * 2 * 4
GAPS = ("Flows_gap1", "Flows_gap-1")
CODE = (
    "LICENSE", "foreground.py", "foreground_data.py", "utils.py", "data/data_utils.py",
    "data/colour_palette.json",
    "models/foreground.py", "models/unet.py", "models/oclr.py", "models/model_utils.py",
    "models/transformers.py",
)


def split_members(dataset, flows, split, names):
    for name in names:
        if not name or Path(name).name != name or name[0] not in "123":
            raise ValueError(f"Invalid synthetic sequence name: {name}")
        images = sorted((dataset / "JPEGImages" / name).glob("*.jpg"))
        if len(images) < 2:
            raise ValueError(f"Expected at least two JPEG frames for {dataset.name}/{name}")
        for image in images:
            yield image, f"{split}/JPEGImages/{name}/{image.name}"
            for layer in range(1, int(name[0]) + 1):
                mask = f"{layer}_{image.stem}.png"
                yield dataset / "AmodalAnnotations" / name / mask, f"{split}/AmodalAnnotations/{name}/{mask}"
        for gap, sources in zip(GAPS, (images[:-1], images[1:])):
            for image in sources:
                relative = f"{gap}/{name}/{image.stem}.flo"
                path = flows / relative
                with path.open("rb") as stream:
                    if stream.read(len(FLOW_HEADER)) != FLOW_HEADER or path.stat().st_size != FLOW_BYTES:
                        raise ValueError(f"Expected a compact 128×224 float32 field: {path}")
                yield path, f"{split}/{relative}"


def write_bundle(out, manifests, members):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, suffix=".zip.tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            for name, sequences in manifests.items():
                archive.writestr(name, "\n".join(sequences) + "\n")
            for path, relative in members:
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing or empty bundle member: {path}")
                archive.write(path, relative)
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(path, count):
    sequences = path.read_text(encoding="utf-8-sig").split()
    if len(sequences) != count or len(set(sequences)) != count:
        raise ValueError(f"Expected {count} distinct sequences in {path}")
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flows", required=True, type=Path, help="Root containing the compact training flow folders")
    parser.add_argument("--train-root", type=Path, default=PROJECT / "Syn-train")
    parser.add_argument("--val-root", type=Path, default=PROJECT / "Syn-val")
    parser.add_argument("--train-sequences", type=Path, help="Override the training sequence list")
    parser.add_argument("--benchmark", action="store_true", help="Bundle only the 30-sequence T4 benchmark")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        train_name = "train_subset.txt" if args.benchmark else "train300.txt"
        train = read_manifest(args.train_sequences or PROJECT / train_name, 30 if args.benchmark else 300)
        manifests = {train_name: train}
        members = [(PROJECT / name, name) for name in CODE]
        if not args.benchmark:
            val = read_manifest(PROJECT / "val_subset.txt", 12)
            if set(train) & set(val):
                raise ValueError("Training and validation sequences must be disjoint.")
            manifests["val_subset.txt"] = val
            members.extend(split_members(args.val_root, args.val_root, "Syn-val", val))
        members.extend(split_members(args.train_root, args.flows, "Syn-train", train))
        out = args.out or Path("oclr_colab_pilot.zip" if args.benchmark else "oclr_colab_train300.zip")
        write_bundle(out, manifests, members)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {out} with {len(train)} training sequences.")


if __name__ == "__main__":
    main()
