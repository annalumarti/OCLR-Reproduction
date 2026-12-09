import torch
import train_synthetic_20k as t
from project_paths import OFFICIAL_CHECKPOINT

if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.60, 0)

    sequences = t.read_manifest(t.VAL_MANIFEST)
    assert len(sequences) == 30

    t.verify_subset(t.VAL_ROOT, sequences, "VAL")

    dataset = t.make_dataset(
        t.VAL_ROOT, sequences, train=False
    )

    loader = t.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    model = t.OCLR(
        t.IN_CHANNELS,
        t.OUT_CHANNELS,
        num_query=t.QUERIES
    )

    checkpoint_path = OFFICIAL_CHECKPOINT

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)

    print("Official checkpoint loaded successfully")
    print("Validation samples:", len(dataset))
    print("Evaluating official pretrained OCLR...")

    with torch.no_grad():
        modal, amodal = t.evaluate(model, loader, device)

    print("=" * 60)
    print("OFFICIAL SYNTHETIC VALIDATION RESULTS")
    print(f"Modal IoU:  {modal * 100:.4f}%")
    print(f"Amodal IoU: {amodal * 100:.4f}%")
    print("=" * 60)
