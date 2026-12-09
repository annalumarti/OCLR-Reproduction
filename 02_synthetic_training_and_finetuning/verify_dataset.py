import train_synthetic_20k as t

train_sequences = t.read_manifest(t.TRAIN_MANIFEST)
val_sequences = t.read_manifest(t.VAL_MANIFEST)

assert len(train_sequences) == 300
assert len(val_sequences) == 30

print("Training sequences:", len(train_sequences))
print("Validation sequences:", len(val_sequences))

t.verify_subset(
    t.TRAIN_ROOT,
    train_sequences,
    "TRAIN"
)

t.verify_subset(
    t.VAL_ROOT,
    val_sequences,
    "VAL"
)

print("\nCreating validation dataset...")

dataset = t.make_dataset(
    t.VAL_ROOT,
    val_sequences,
    train=False
)

print("Dataset length:", len(dataset))

loader = t.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

print("\nLoading one validation batch...")

batch = next(iter(loader))

def inspect(value, name="Batch"):
    if hasattr(value, "shape"):
        print(name, "shape:", tuple(value.shape))
        print(name, "dtype:", value.dtype)

    elif isinstance(value, dict):
        for key, item in value.items():
            inspect(item, f"{name}.{key}")

    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            inspect(item, f"{name}[{i}]")

    else:
        print(name, "type:", type(value).__name__)

inspect(batch)

print("\nDATASET VERIFICATION PASSED")
print("No training performed.")
print("No dataset files modified.")