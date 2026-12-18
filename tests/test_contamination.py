from adaptai.contamination import TrainingIndex, scan


def item(question):
    return {"question": question, "answer": "It is 1.\n#### 1"}


def test_excluded_training_rows_do_not_flag_the_evaluation_item():
    index = TrainingIndex([item("How many cards?"), item("What is the price?")])
    result = scan(index, [item("WHAT  is the price?")], {1}, "gsm8k")
    assert result["flagged"] == []
    assert result["matches_to_excluded_rows"] == [{"index": 0, "exact_question": [1]}]


def test_near_match_below_thirteen_words():
    index = TrainingIndex([item("one two three four five six seven eight nine ten")])
    result = scan(index, [item("one two three four five six seven eight nine now")], set(), "gsm8k")
    assert result["flagged"][0]["near_question"] == [0]
    assert "exact_question" not in result["flagged"][0]


def test_check_all_options_without_joining_unrelated_choices():
    phrase = "one two three four five six seven eight nine ten eleven twelve"
    index = TrainingIndex([item(phrase + " thirteen")])
    rows = [{"question": phrase, "choices": ["no", "THIRTEEN"]},
            {"question": "other", "choices": [phrase, "thirteen"]}]
    assert scan(index, rows, set(), "mmlu")["flagged"] == [{"index": 0, "shared_13gram": [0]}]
    example = {"ctx_a": phrase, "ctx_b": "", "activity_label": "Test",
               "endings": ["no", "no", "no", "thirteen"], "label": "0"}
    assert scan(index, [example], set(), "hellaswag")["flagged"] == [{"index": 0, "shared_13gram": [0]}]
