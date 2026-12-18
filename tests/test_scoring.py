"""Padding must not change any score: batched results == one-at-a-time results."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from adaptai.scoring import continuation_logprobs, make_batches, next_token_logprobs  # noqa: E402

PAD = 0


@pytest.fixture(scope="module")
def tiny_lm():
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    return transformers.Qwen2ForCausalLM(config).eval()


def full_logprobs(lm, seq):
    with torch.no_grad():
        logits = lm(input_ids=torch.tensor([seq])).logits[0].float()
    return torch.log_softmax(logits, dim=-1)


def test_make_batches_respects_budget():
    lengths = [5, 50, 7, 30, 30, 2]
    batches = make_batches(lengths, max_tokens=60, max_batch=3)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) <= 3 and max(lengths[i] for i in b) * len(b) <= 60 or len(b) == 1


def test_next_token_logprobs_padding_invariant(tiny_lm):
    seqs = [[5, 9, 3, 7, 11, 2], [4, 8], [1, 2, 3, 4], [6]]
    cands = [10, 20, 30, 40]
    batched = next_token_logprobs(tiny_lm, seqs, cands, PAD, max_tokens=1000, max_batch=4)
    for seq, got in zip(seqs, batched):
        expected = full_logprobs(tiny_lm, seq)[-1, cands].tolist()
        assert got == pytest.approx(expected, abs=1e-5)


def test_continuation_logprobs_padding_invariant(tiny_lm):
    contexts = [[5, 9, 3], [4], [1, 2, 3, 4, 5, 6]]
    conts = [[7, 11], [8, 12, 13, 14], [9]]
    batched = continuation_logprobs(tiny_lm, contexts, conts, PAD, max_tokens=1000, max_batch=8)
    for ctx, cont, got in zip(contexts, conts, batched):
        lp = full_logprobs(tiny_lm, ctx + cont)
        expected = [lp[len(ctx) - 1 + t, tok].item() for t, tok in enumerate(cont)]
        assert got == pytest.approx(expected, abs=1e-5)


def test_continuation_rejects_empty(tiny_lm):
    with pytest.raises(ValueError):
        continuation_logprobs(tiny_lm, [[]], [[1]], PAD)
