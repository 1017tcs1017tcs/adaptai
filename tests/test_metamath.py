from adaptai.metamath import grams, overlaps, training_row


def test_overlap_detects_heldout_passage_in_solution():
    sentence = "A farmer takes thirteen sheep down the same road every morning before dawn"
    heldout = set(grams(sentence))
    assert overlaps("New question", sentence.upper(), "Different target", heldout)
    assert overlaps("New question", "Different raw answer", sentence, heldout)
    assert not overlaps("Unrelated question", "Some original working", "#### 4", heldout)


def test_metamath_target_uses_the_augmented_questions_answer():
    item = {"query": "What is x?", "response": "The equation gives x = 5.\n#### 5\nThe answer is: 5"}
    assert training_row(item) == {"question": "What is x?", "answer": "The equation gives x = 5.\n#### 5"}
    assert training_row({**item, "response": "The equation gives x = 5.\n#### 5\nThe answer is: 19"}) is None
