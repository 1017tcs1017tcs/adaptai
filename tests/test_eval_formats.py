import pytest

from adaptai.eval_gsm8k import score
from adaptai.eval_hellaswag import build_item, preprocess
from adaptai.eval_mmlu import build_prompt, format_question, summarize
from adaptai import runinfo


def test_mmlu_prompt_format():
    shots = [{"question": "1+1=?", "choices": ["1", "2", "3", "4"], "answer": 1}]
    q = {"question": " 2+2=? ", "choices": ["3", "4", "5", "6"], "answer": 1}
    prompt = build_prompt("college_mathematics", shots, q)
    assert prompt == (
        "The following are multiple choice questions (with answers) about college mathematics.\n\n"
        "1+1=?\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer: B\n\n"
        "2+2=?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer:"
    )
    assert format_question("q", ["a", "b", "c", "d"]).endswith("Answer:")


def test_mmlu_summary_pools_questions():
    rows = [{"subject": "a", "correct": True}] * 3 + [{"subject": "b", "correct": False}]
    s = summarize(rows, {"g": ["a", "b"], "missing": ["zzz"]})
    assert s["groups"]["g"]["n"] == 4
    assert s["groups"]["g"]["accuracy"] == pytest.approx(0.75)
    assert s["groups"]["g"]["macro_accuracy"] == pytest.approx(0.5)
    assert "missing" not in s["groups"]


def test_hellaswag_preprocessing_matches_harness():
    assert preprocess(" Doing a thing [title] How to stay calm [step] Breathe.  Then ") == \
        "Doing a thing. How to stay calm Breathe. Then"
    example = {"activity_label": "Removing ice from car", "ctx_a": "Then, the man writes over the snow.",
               "ctx_b": "then", "endings": ["a", "b [step] c", "d", "e"], "label": "3"}
    query, endings, gold = build_item(example)
    assert query == "Removing ice from car: Then, the man writes over the snow. Then"
    assert endings[1] == "b c" and gold == 3


def test_gsm8k_scoring():
    gens = [
        {"response": "5 + 13 = 18\n#### 18", "n_output_tokens": 9, "truncated": False},
        {"response": "So the answer is \\boxed{7}.", "n_output_tokens": 8, "truncated": False},
        {"response": "I think 3", "n_output_tokens": 3, "truncated": True},
    ]
    rows, summary = score(["q1", "q2", "q3"], [18.0, 7.0, 4.0], gens)
    assert [r["correct_flexible"] for r in rows] == [True, True, False]
    assert [r["correct_strict"] for r in rows] == [True, False, False]
    assert summary["accuracy_flexible"] == pytest.approx(2 / 3)
    assert summary["accuracy_strict"] == pytest.approx(1 / 3)
    assert summary["hash_format_rate"] == pytest.approx(1 / 3)
    assert summary["truncated_rate"] == pytest.approx(1 / 3)
    assert summary["parse_failure_rate"] == 0
    rows, summary = score(["q"], [5.0], [{"response": "I cannot solve this.", "n_output_tokens": 4,
                                          "truncated": False}])
    assert rows[0]["parse_fail"] and not rows[0]["correct_flexible"]
    assert summary["parse_failure_rate"] == 1.0


def test_final_eval_guard(monkeypatch):
    runinfo.assert_final_eval_allowed(is_baseline=True)  # baselines are always allowed
    monkeypatch.setattr(runinfo, "SELECTED_LRS", "configs/does_not_exist.yaml")
    with pytest.raises(SystemExit):
        runinfo.assert_final_eval_allowed(is_baseline=False)


def test_fewshot_prompt_format():
    from adaptai.eval_gsm8k import build_fewshot_prefix, cut_at_stop_strings, fewshot_prompt

    train = [{"question": " A has 2 apples. ", "answer": "2 + 1 = <<2+1=3>>3\n#### 3"},
             {"question": "B?", "answer": "5\n#### 5"}, {"question": "C?", "answer": "unused\n#### 9"}]
    prefix = build_fewshot_prefix(train, 2)
    assert prefix == "Question: A has 2 apples.\nAnswer: 2 + 1 = 3\n#### 3\n\nQuestion: B?\nAnswer: 5\n#### 5\n\n"
    assert fewshot_prompt(prefix, " D? ").endswith("Question: D?\nAnswer:")
    assert cut_at_stop_strings(" 4 + 4 = 8\n#### 8\n\nQuestion: next one") == (" 4 + 4 = 8\n#### 8\n\n", True)
    assert cut_at_stop_strings("So 16. Answer: 16 Question: A man") == ("So 16. Answer: 16 ", True)
    assert cut_at_stop_strings("#### 8") == ("#### 8", False)


def test_plain_zero_shot_prompt_has_no_special_tokens():
    from adaptai.eval_gsm8k import build_fewshot_prefix, fewshot_prompt

    prompt = fewshot_prompt(build_fewshot_prefix([], 0), " How many? ")
    assert prompt == "Question: How many?\nAnswer:" and "<|" not in prompt
