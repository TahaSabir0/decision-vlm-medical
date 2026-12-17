"""CPU checks of decision_vlm.packed.make_layout: the causal (B4-ML) mask equals K separate causal prompts sharing a prefix,
and the default (arm C) mask is unchanged."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch  # noqa: E402

from decision_vlm.packed import PAD, PREFIX, make_layout  # noqa: E402

PREFIXES = [5, 3]
BLOCKS = [[2, 4, 1], [3, 2]]
WIDTH = max(p + sum(b) for p, b in zip(PREFIXES, BLOCKS)) + 2  # some right padding


def expected(row, causal):
    p, lens = PREFIXES[row], BLOCKS[row]
    seg = [PREFIX] * p + [k for k, n in enumerate(lens) for _ in range(n)]
    n = len(seg)
    seg += [PAD] * (WIDTH - n)
    m = torch.zeros(WIDTH, WIDTH, dtype=torch.bool)
    for qi in range(WIDTH):
        for ki in range(n):
            if seg[qi] == PAD:
                ok = True
            elif seg[qi] == PREFIX:
                ok = seg[ki] == PREFIX and (ki <= qi or not causal)
            else:
                ok = seg[ki] == PREFIX or (seg[ki] == seg[qi] and (ki <= qi or not causal))
            m[qi, ki] = ok
    return m


def test_causal_mask_is_separate_prompts():
    lay = make_layout(PREFIXES, BLOCKS, WIDTH, "cpu", causal=True)
    for r in range(len(PREFIXES)):
        assert torch.equal(lay.mask[r, 0], expected(r, True))


def test_noncausal_mask_unchanged():
    lay = make_layout(PREFIXES, BLOCKS, WIDTH, "cpu")
    for r in range(len(PREFIXES)):
        assert torch.equal(lay.mask[r, 0], expected(r, False))


def test_causal_attention_equals_separate_prompts():
    """One softmax-attention layer over the packed row == the same layer over each [prefix + block_k] prompt."""
    torch.manual_seed(0)
    d = 8
    lay = make_layout(PREFIXES, BLOCKS, WIDTH, "cpu", causal=True)
    for r, (p, lens) in enumerate(zip(PREFIXES, BLOCKS)):
        x = torch.randn(WIDTH, d)
        s = (x @ x.T) / d ** 0.5
        packed = torch.softmax(s.masked_fill(~lay.mask[r, 0], float("-inf")), -1) @ x
        t = p
        for n in lens:
            sep = torch.cat([x[:p], x[t:t + n]])
            ss = (sep @ sep.T) / d ** 0.5
            causal = torch.ones(p + n, p + n, dtype=torch.bool).tril()
            out = torch.softmax(ss.masked_fill(~causal, float("-inf")), -1) @ sep
            assert torch.allclose(packed[t:t + n], out[p:], atol=1e-6)
            assert torch.allclose(packed[:p], out[:p], atol=1e-6)
            t += n
