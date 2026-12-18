"""Write slide excerpts verbatim, including indentation, from one-based source ranges."""

from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@dataclass(frozen=True)
class Excerpt:
    path: str
    ranges: tuple[tuple[int, int], ...]
    expected: str

    @property
    def caption(self):
        spans = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in self.ranges)
        return f"{self.path}, lines {spans}"

    def extract(self):
        source = (ROOT / self.path).read_text().splitlines()
        parts = []
        previous = 0
        for start, end in self.ranges:
            if not previous < start <= end <= len(source):
                raise ValueError(f"Invalid source range: {self.caption}")
            if parts and any(line.strip() for line in source[previous : start - 1]):
                first = source[start - 1]
                parts.append(first[: len(first) - len(first.lstrip())] + "# ...")
            parts.extend(source[start - 1 : end])
            previous = end
        if not any(self.expected in line for line in parts) or len(parts) > 12:
            raise ValueError(f"Review source lines for {self.caption}")
        return "\n".join(parts) + "\n"


EXCERPTS = {
    "answer": Excerpt("src/adaptai/answer.py", ((71, 76),), "def extract_flexible"),
    "gsm8k_scoring": Excerpt("src/adaptai/answer.py", ((38, 40), (71, 76), (79, 80)), "def is_correct"),
    "mmlu": Excerpt("src/adaptai/eval_mmlu.py", ((145, 147), (149, 150)), "pred = max"),
    "letter_logprobs": Excerpt("src/adaptai/scoring.py", ((172, 179),), "torch.log_softmax"),
    "hellaswag": Excerpt("src/adaptai/eval_hellaswag.py", ((89, 90), (93, 93)), "pred = argmax(mean)"),
    "min_k": Excerpt("scripts/check_contamination.py", ((21, 23),), "def min_k"),
    "clean_solution": Excerpt("src/adaptai/data.py", ((107, 113),), "def clean_solution"),
    "prompt_mask": Excerpt("src/adaptai/data.py", ((142, 146), (149, 150), (153, 153)), "[IGNORE_INDEX]"),
    "select_lr": Excerpt("src/adaptai/select_lr.py", ((44, 53),), "best = min(rows"),
}


def main():
    folder = HERE / "excerpts"
    folder.mkdir(exist_ok=True)
    for name, excerpt in EXCERPTS.items():
        (folder / f"{name}.txt").write_text(excerpt.extract())


if __name__ == "__main__":
    main()
