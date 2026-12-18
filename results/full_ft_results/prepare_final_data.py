import json
from pathlib import Path
from datasets import load_from_disk, DatasetDict

SPLIT_SEED = 42

dataset = load_from_disk("data/gsm8k_original")

original = dataset["train"].add_column(
    "original_index",
    list(range(len(dataset["train"])))
)

split = original.train_test_split(
    test_size=500,
    seed=SPLIT_SEED,
    shuffle=True
)

train_data = split["train"]
val_data = split["test"]
test_data = dataset["test"]

assert len(train_data) == 6973
assert len(val_data) == 500
assert len(test_data) == 1319

train_indices = list(train_data["original_index"])
val_indices = list(val_data["original_index"])

assert not set(train_indices) & set(val_indices)
assert set(train_indices + val_indices) == set(range(7473))

final_data = DatasetDict({
    "train": train_data,
    "validation": val_data,
    "test": test_data
})

final_data.save_to_disk("data/gsm8k_final")

manifest = {
    "dataset": "openai/gsm8k",
    "configuration": "main",
    "split_seed": SPLIT_SEED,
    "train_indices": train_indices,
    "validation_indices": val_indices
}

Path("gsm8k_split_seed42.json").write_text(
    json.dumps(manifest, indent=2)
)

print("Dataset preparation completed!")
print("Training examples:", len(train_data))
print("Validation examples:", len(val_data))
print("Test examples:", len(test_data))
print("Overlap between training and validation: 0")
print("Dataset saved to: data/gsm8k_final")
print("Split manifest: gsm8k_split_seed42.json")
