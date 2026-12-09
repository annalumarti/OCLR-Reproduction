import torch
import train_synthetic_20k as t

from project_paths import CHECKPOINT_DIR

torch.set_num_threads(2)

device = torch.device("cuda")

sequences = t.read_manifest(t.VAL_MANIFEST)

dataset = t.make_dataset(
    t.VAL_ROOT,
    sequences[:1],
    train=False
)

loader = t.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

print("Creating OCLR model...")

model = t.OCLR(
    t.IN_CHANNELS,
    t.OUT_CHANNELS,
    num_query=t.QUERIES
)

checkpoint_path = (
    CHECKPOINT_DIR
    / "synthetic_subset_20k"
    / "best_modal.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

del checkpoint

model.to(device)
model.eval()

print("Checkpoint loaded successfully.")
print("Running inference on one validation sequence...")

with torch.no_grad():
    modal, amodal = t.evaluate(
        model,
        loader,
        device
    )

print("\nINFERENCE VERIFICATION")
print("Modal IoU:", modal)
print("Amodal IoU:", amodal)
print("Inference completed successfully.")
print("Device: CUDA")
print("No training performed.")
print("No checkpoints modified.")