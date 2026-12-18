"""Rebuild the selected variant's per-item MMLU shot counts from the pinned base tokenizer and dataset."""
import json
from collections import Counter

from datasets import load_dataset

from adaptai.config import REPO_ROOT, load_base_config, load_yaml
from adaptai.data import load_tokenizer
from adaptai.eval_mmlu import fitting_shot_count, manifest_protocol


def main():
    cfg = load_base_config()
    mmlu = cfg["mmlu"]
    path = REPO_ROOT / mmlu["shot_manifest"]
    tokenizer = load_tokenizer(cfg)
    groups = load_yaml("mmlu_subjects.yaml")
    counts = {}
    for subject in (s for group in groups.values() for s in group):
        ds = load_dataset(mmlu["id"], subject, revision=mmlu["revision"])
        shots = list(ds["dev"])[:mmlu["num_shots"]]
        counts[subject] = [fitting_shot_count(tokenizer, subject, shots, q, cfg["model"]["context_length"])
                           for q in ds["test"]]
    # Keep each subject's array on one line so the mapping is easy to compare between variants.
    subjects = ",\n".join(f'    {json.dumps(s)}: {json.dumps(ks)}' for s, ks in counts.items())
    path.write_text('{\n  "protocol": ' + json.dumps(manifest_protocol(cfg)) +
                    ',\n  "shots_by_subject": {\n' + subjects + '\n  }\n}\n')
    print(path, sorted(Counter(k for ks in counts.values() for k in ks).items()))


if __name__ == "__main__":
    main()
