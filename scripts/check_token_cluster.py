"""Is <|im_end|> in a cluster of near-identical, rarely-trained embeddings in the Base model? (plan §8, Dec 3)"""
import glob

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

for name, rid, rev in [("Base", "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
                       ("Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")]:
    path = snapshot_download(rid, revision=rev)
    with safe_open(glob.glob(path + "/*.safetensors")[0], "pt") as s:
        E = s.get_tensor("model.embed_tokens.weight").float()
    tok = AutoTokenizer.from_pretrained(rid, revision=rev)
    im_end, eot = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    unit = F.normalize(E, dim=1)
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    for label, tid in [("<|im_start|>", im_start), ("<|im_end|>", im_end), ("<|endoftext|>", eot)]:
        cos = unit @ unit[tid]
        cos[tid] = -1
        close = int((cos > 0.9).sum())
        nn = torch.topk(cos, 3)
        names = ", ".join(f"{tok.convert_ids_to_tokens(i.item())!r}:{v:.3f}" for v, i in zip(nn.values, nn.indices))
        print(f"{name:8s} {label:14s} tokens with cosine > 0.9: {close:6d} | nearest: {names}")
    norms = E.norm(dim=1)
    print(f"{name:8s} tokens with embedding norm < 0.5: {int((norms < 0.5).sum())} of {E.shape[0]}")
