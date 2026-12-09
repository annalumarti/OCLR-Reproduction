import gc
import torch

from models.oclr import OCLR
from project_paths import CHECKPOINT_DIR, OFFICIAL_CHECKPOINT

checkpoints = {
    "Official pretrained": OFFICIAL_CHECKPOINT,
    "Synthetic-300 (3K)": (
        CHECKPOINT_DIR
        / "synthetic_subset_from_scratch"
        / "best_modal.pth"
    ),
    "Synthetic-300 (10K)": (
        CHECKPOINT_DIR
        / "synthetic_subset_extended"
        / "best_modal.pth"
    ),
    "Synthetic-300 (20K)": (
        CHECKPOINT_DIR
        / "synthetic_subset_20k"
        / "best_modal.pth"
    ),
}

passed = 0

for name, path in checkpoints.items():
    print("\nChecking:", name)

    model = OCLR(4, 3, num_query=3)

    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    assert parameters == 20660932

    print("Checkpoint loaded successfully")
    print("Model parameters:", parameters)
    print("Strict parameter matching: PASSED")

    passed += 1

    del model, checkpoint
    gc.collect()

print("\nFINAL RESULT")
print("Compatible checkpoints:", passed, "/", len(checkpoints))
print("No training performed.")
print("No checkpoints modified.")