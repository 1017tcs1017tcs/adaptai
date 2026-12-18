"""S3.5 decision rule (revised Dec 3): token agreement within 0.5 pt of the floor AND GSM8K within +/- 1 pt."""
import pytest

from adaptai.export import GSM8K_TOLERANCE, TOP1_MARGIN, check_verdict


def test_constants_match_plan():
    assert TOP1_MARGIN == 0.005 and GSM8K_TOLERANCE == 0.01


def test_token_criterion():
    assert check_verdict(0.9807, 0.9831, None, None)["token_agreement_ok"]      # 0.24 pt below floor
    assert check_verdict(0.9781, 0.9831, None, None)["token_agreement_ok"]      # exactly 0.5 pt below
    assert not check_verdict(0.9770, 0.9831, None, None)["token_agreement_ok"]  # 0.61 pt below


def test_gsm8k_criterion():
    assert check_verdict(0.99, 0.99, 0.80, 0.81)["passed"]       # +1 question of 100
    assert check_verdict(0.99, 0.99, 0.80, 0.79)["passed"]       # -1 question
    assert not check_verdict(0.99, 0.99, 0.80, 0.82)["passed"]   # +2 questions
    assert check_verdict(1.0, 1.0, None, None)["passed"]         # skipped: identical logits


def test_compare_logits():
    torch = pytest.importorskip("torch")
    from adaptai.export import compare_logits

    ref = [torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])]
    same = compare_logits(ref, [ref[0].clone()])
    assert same["top1_agreement"] == 1.0 and same["max_abs_logit_gap"] == 0.0 and same["mean_kl"] == pytest.approx(0.0, abs=1e-7)
    flipped = compare_logits(ref, [torch.tensor([[1.0, 2.0, 0.0], [0.0, 3.0, 1.0]])])
    assert flipped["top1_agreement"] == 0.5 and flipped["max_abs_logit_gap"] == 1.0 and flipped["mean_kl"] > 0
