"""Multi-label, cheap path: one sequence per case, its K label questions as short branches off one shared state.

A case's deck rows (decision_vlm.multilabel, one noul row per label, consecutive) share their state: the images and the
original question. Run one by one, that state is encoded K times (K = 20 for chestdr). Here it is encoded once.

Arm C (elephant-1, OneJev `81ce62f` + serve.patch, read in code 18 Nov). Elephant's noncausal mode is two blocks per
prompt: prefix (system turn + state, images included) and suffix (question, options, answer line); full-attention
layers are bidirectional within a block and see earlier blocks; the prefix never sees the suffix; GatedDeltaNet
layers are causal. So packing [prefix | suffix_1 | ... | suffix_K] is EXACTLY the K separate prompts when:
  * full-attention layers get the mask  key in prefix  OR  (query and key in the same suffix);
  * every suffix's positions continue from the prefix's last position (as in its own prompt);
  * every GatedDeltaNet layer runs suffix k >= 2 again from the prefix's final memory ([prefix + suffix_k] as its
    own sequence; suffix 1 follows the prefix directly), the restart scheme of Perplexity's IsolatedQuestions.
OneJev's own `--share-prefix` (train/shared.py) cannot be used: causal slot_lm only, text only, and its packing
would let suffix 2 read suffix 1 through the recurrent layers. Readout = slot_lm (frozen LM-head rows of the slot
letters at each suffix's last token), the same tensor `train.common.batch_scores` takes. `check_reference` compares
the packed logits with OneJev's per-row path on real cases.

Arm F (pplx-decider-flash-v1.3, `pplx_decider` @PPLX_REVISION, read in code 18 Nov). Perplexity ships this layout:
`mode="isolated"` ("one sequence per request with isolated questions, the training layout"), native noul questions
(options false / true). Its mask differs from C's in one point: the context also attends to the questions, so it
is not identical to their `separate` evaluation mode; it is their training layout, used here for training and
scoring alike. State = the original question; images passed as PIL (the baseline's 768² cap); questions = the noul rows.

Hooks stay active until `clear()`: with gradient checkpointing the layers are recomputed during backward and must
see the same layout.
"""
from __future__ import annotations

import functools
import os
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch

PREFIX, PAD = -1, -3
RERUN = os.environ.get("DVLM_PACKED_RERUN", "0") == "1"  # 1: re-run prefixes in the recurrent layers (the check path)
YES_NO = ("yes", "no")


def group_cases(rows: Sequence[dict]) -> list[list[int]]:
    """Row indices per case, in deck order; checks that each case's rows are consecutive and complete."""
    cases: list[list[int]] = []
    seen = set()
    for i, r in enumerate(rows):
        cid = r["meta"]["case_id"]
        if cases and rows[cases[-1][0]]["meta"]["case_id"] == cid:
            cases[-1].append(i)
            continue
        if cid in seen:
            raise ValueError(f"case {cid} rows are not consecutive")
        seen.add(cid)
        cases.append([i])
    for c in cases:
        m = rows[c[0]]["meta"]
        if [rows[i]["meta"]["label_index"] for i in c] != list(range(m["n_labels"])):
            raise ValueError(f"case {m['case_id']}: label rows incomplete or out of order")
        if len({rows[i]["state"] for i in c}) != 1:
            raise ValueError(f"case {m['case_id']}: label rows do not share one state")
    return cases


def case_meta(rows, case):
    m = rows[case[0]]["meta"]
    gold = [rows[i]["meta"]["label_index"] for i in case if next(iter(rows[i]["target"])) == "yes"]
    return {"id": m["case_id"], "dataset": m["dataset"], "labels": m["labels"], "sep": m["sep"],
            "gold": gold, "gold_answer": m["gold_answer"]}


def label_order(n: int, seed: int | None) -> list[int]:
    order = list(range(n))
    if seed is not None:
        random.Random(seed).shuffle(order)
    return order


# ---------------------------------------------------------------------- arm C: packed elephant prompts

@dataclass
class Packed:
    prefix: list[int]
    blocks: list[list[int]]
    block_rows: list[int]          # deck row index of each block
    yes_no: list[tuple[int, int]]  # slot index of "yes" and of "no" in each block's rendering
    proc: dict                     # processor tensors of the case's images (pixel_values, image_grid_thw, ...)
    mm_types: list[int] | None     # mm_token_type_ids of the prefix, if the processor gives them

    @property
    def length(self) -> int:
        return len(self.prefix) + sum(map(len, self.blocks))


@dataclass
class Layout:
    segments: torch.Tensor   # [B, W] PREFIX / block index / PAD
    offsets: torch.Tensor    # [B, W] position within the block
    boundaries: torch.Tensor  # [B] prefix length (right padding: the prefix starts at 0)
    restarts: list[tuple[int, int, int]]  # (row, begin, end) of blocks 2..K
    mask: torch.Tensor       # [B, 1, W, W] bool, True = attend
    ranges: tuple = ()       # (prefixes, blocks) for fast_linear_attn


def make_layout(prefix_lens: Sequence[int], block_lens: Sequence[Sequence[int]], width: int, device,
                causal: bool = False) -> Layout:
    """causal=False: elephant's block-bidirectional mask (arm C). causal=True: plain Qwen's causal mask restricted to
    [prefix | own block] (arm B4-ML), i.e. exactly K separate causal prompts sharing one prefix."""
    bsz = len(prefix_lens)
    seg = torch.full((bsz, width), PAD, dtype=torch.long)
    off = torch.zeros((bsz, width), dtype=torch.long)
    restarts = []
    for r, (p, lens) in enumerate(zip(prefix_lens, block_lens)):
        seg[r, :p] = PREFIX
        t = p
        for k, n in enumerate(lens):
            seg[r, t:t + n] = k
            off[r, t:t + n] = torch.arange(n)
            if k:
                restarts.append((r, t, t + n))
            t += n
    q, k = seg[:, :, None], seg[:, None, :]
    valid_k = k != PAD
    allowed = (k == PREFIX) | ((q == k) & (q >= 0))
    if causal:
        idx = torch.arange(width)
        allowed = allowed & (idx[None, None, :] <= idx[None, :, None])  # key position <= query position
    allowed = allowed | ((q == PAD) & valid_k)  # padding queries: any valid key, so no row is empty; unused
    allowed = allowed & valid_k
    return Layout(seg.to(device), off.to(device), torch.tensor(list(prefix_lens), device=device), restarts,
                  allowed[:, None].to(device), ranges(seg, PREFIX))


class PackedHooks:
    """Installs the packed layout on a Qwen3.5 text model (no effect while `layout` is None)."""

    def __init__(self, text_model) -> None:
        self.layout: Layout | None = None
        for layer, kind in zip(text_model.layers, text_model.config.layer_types):
            if kind == "linear_attention":
                att = layer.linear_attn
                att.forward = functools.partial(self._restarted, att.forward, att)
            elif kind != "full_attention":
                raise ValueError(f"unexpected layer type {kind!r}")
        text_model.register_forward_pre_hook(self._inputs, with_kwargs=True)

    def _inputs(self, module, args, kwargs):
        lay = self.layout
        if lay is None:
            return args, kwargs
        if args:
            raise ValueError("packed layout needs keyword inputs to the text model")
        emb = kwargs.get("inputs_embeds")
        if emb is None:
            emb = module.embed_tokens(kwargs["input_ids"])
        pos = kwargs.get("position_ids")
        if pos is None:
            pos = torch.arange(emb.shape[1], device=emb.device).view(1, 1, -1).expand(4, emb.shape[0], -1)
        elif pos.ndim == 2:
            pos = pos[None].expand(4, -1, -1)
        last = pos.gather(-1, (lay.boundaries - 1).view(1, -1, 1).expand(pos.shape[0], -1, 1))
        kwargs["position_ids"] = torch.where(lay.segments >= 0, last + 1 + lay.offsets, pos)
        # right padding: the recurrent layers need no padding mask (padding only follows real tokens)
        kwargs["attention_mask"] = {"full_attention": lay.mask, "linear_attention": None}
        return args, kwargs

    def _restarted(self, forward, attention, hidden_states, *args, attention_mask=None, **kwargs):
        lay = self.layout
        if lay is not None and lay.restarts and not RERUN:
            prefixes, blocks = lay.ranges
            return fast_linear_attn(attention, hidden_states, prefixes, blocks)
        out = forward(hidden_states, *args, attention_mask=attention_mask, **kwargs)
        if lay is None or not lay.restarts:
            return out
        bsz, width, dim = hidden_states.shape
        bnd = lay.boundaries.tolist()
        sources, targets = [], []
        for r, s, e in lay.restarts:
            sources.append([*range(r * width, r * width + bnd[r]), *range(r * width + s, r * width + e)])
            targets.extend(range(r * width + s, r * width + e))
        longest = max(map(len, sources))
        dev = hidden_states.device
        # right-padded: [prefix + block] then padding; causal recurrence, so padding never reaches real tokens
        index = torch.tensor([row + [row[-1]] * (longest - len(row)) for row in sources], device=dev)
        flat = hidden_states.reshape(bsz * width, dim)
        widest = max(attention.conv_dim, dim) * (longest + attention.conv_kernel_size - 1)
        step = max(1, (2**31 - 1) // widest)  # as Perplexity: keep each call under 32-bit indexing
        rerun = torch.cat([forward(flat[index[i:i + step]], *args, attention_mask=None, **kwargs)
                           for i in range(0, len(sources), step)])
        kept = torch.cat([rerun[j, len(src) - (e - s):len(src)] for j, (src, (_, s, e)) in
                          enumerate(zip(sources, lay.restarts))])
        res = out.reshape(bsz * width, -1).index_put((torch.tensor(targets, device=dev),), kept)
        return res.view(bsz, width, -1)


def fast_linear_attn(att, hidden_states, prefixes, blocks):
    """Qwen3.5 GatedDeltaNet over a packed batch without re-running any prefix (the default; DVLM_PACKED_RERUN=1 uses
    the re-run of `PackedHooks._restarted` instead, kept as the check).

    prefixes: (row, start, end) of each row's shared context; blocks: (row, start, end) of every question block.
    Same math as the stock forward (transformers modeling_qwen3_5, no cache): projections per token, causal depthwise
    conv, gated delta rule, gated norm, out_proj. The prefixes run as one left-padded batch (zero inputs before the
    first real token keep the conv history and the recurrent state at zero, so left padding is exact) and return their
    final recurrent state; each block then runs as its own sequence from that state, its conv seeing the prefix's last
    kernel-1 inputs. Kernels = the modeling module's own (fla / causal-conv1d through transformers' hub fallback).
    Positions outside every range (padding) get a zero output."""
    import sys

    mod = sys.modules[type(att).__module__]
    bsz, width, dim = hidden_states.shape
    dev = hidden_states.device
    kc = att.conv_kernel_size
    zero = bsz * width
    flat = torch.cat([hidden_states.reshape(bsz * width, dim), hidden_states.new_zeros(1, dim)])
    pre_end = {}
    for r, s, e in prefixes:
        if e - s < kc - 1:
            raise ValueError("prefix shorter than the conv kernel")
        pre_end[r] = e
    pmax = max(e - s for _, s, e in prefixes)
    ia = torch.tensor([[zero] * (pmax - (e - s)) + list(range(r * width + s, r * width + e)) for r, s, e in prefixes],
                      device=dev)
    lb = [(kc - 1) + (e - s) for _, s, e in blocks]
    lmax = max(lb)
    ib = torch.tensor([list(range(r * width + pre_end[r] - (kc - 1), r * width + pre_end[r]))
                       + list(range(r * width + s, r * width + e)) + [zero] * (lmax - n)
                       for (r, s, e), n in zip(blocks, lb)], device=dev)

    def run(index, skip, init, final):
        x = flat[index]
        n, length, _ = x.shape
        mixed = mod.causal_conv1d_fn(att.in_proj_qkv(x).transpose(1, 2), att.conv1d.weight.squeeze(1), att.conv1d.bias,
                                     activation=att.activation).transpose(1, 2)[:, skip:]
        x = x[:, skip:]
        length -= skip
        z = att.in_proj_z(x).reshape(n, length, -1, att.head_v_dim)
        b, a = att.in_proj_b(x), att.in_proj_a(x)
        q, k, v = torch.split(mixed, [att.key_dim, att.key_dim, att.value_dim], dim=-1)
        q = q.reshape(n, length, -1, att.head_k_dim)
        k = k.reshape(n, length, -1, att.head_k_dim)
        v = v.reshape(n, length, -1, att.head_v_dim)
        beta = b.sigmoid()
        g = -att.A_log.float().exp() * torch.nn.functional.softplus(a.float() + att.dt_bias)
        if att.num_v_heads // att.num_k_heads > 1:
            q = q.repeat_interleave(att.num_v_heads // att.num_k_heads, dim=2)
            k = k.repeat_interleave(att.num_v_heads // att.num_k_heads, dim=2)
        core, state = mod.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=init,
                                                       output_final_state=final, use_qk_l2norm_in_kernel=True)
        core = att.norm(core.reshape(-1, att.head_v_dim), z.reshape(-1, att.head_v_dim)).reshape(n, length, -1)
        return att.out_proj(core), state

    out_a, s_p = run(ia, 0, None, True)
    row_of = {r: j for j, (r, _, _) in enumerate(prefixes)}
    out_b, _ = run(ib, kc - 1, s_p[torch.tensor([row_of[r] for r, _, _ in blocks], device=dev)], False)
    out = flat.new_zeros(bsz * width + 1, out_a.shape[-1])
    tgt_a = ia.reshape(-1)
    keep_a = tgt_a != zero
    out = out.index_put((tgt_a[keep_a],), out_a.reshape(-1, out_a.shape[-1])[keep_a])
    tgt_b = ib[:, kc - 1:].reshape(-1)
    keep_b = tgt_b != zero
    out = out.index_put((tgt_b[keep_b],), out_b.reshape(-1, out_b.shape[-1])[keep_b])
    return out[:zero].view(bsz, width, -1)


def ranges(segments: torch.Tensor, prefix_value: int):
    """(prefixes, blocks) as (row, start, end) from a [B, W] segment map (prefix_value = context, >= 0 = blocks)."""
    seg = segments.tolist()
    prefixes, blocks = [], []
    for r, row in enumerate(seg):
        cur, start = None, 0
        for t, v in enumerate(row + [None]):
            if v != cur:
                if cur == prefix_value:
                    prefixes.append((r, start, t))
                elif cur is not None and cur >= 0:
                    blocks.append((r, start, t))
                cur, start = v, t
    return prefixes, blocks


def _text_model(model):
    found = [m for m in model.modules() if type(m).__name__.endswith("TextModel") and hasattr(m, "layers")]
    if len(found) != 1:
        raise ValueError(f"expected one Qwen3.5 text model under {type(model).__name__}, found {len(found)}")
    return found[0]


class CBackend:
    """elephant-1 (or any OneJev multimodal Qwen3.5 checkpoint) with the noncausal slot_lm readout, packed."""

    arm = "C"
    noncausal = True

    def __init__(self, bundle) -> None:
        from qev.readout import HiddenCapture

        if (bundle.readout is None or bool(bundle.readout.config.noncausal) != self.noncausal
                or bundle.readout.config.head):
            kind = "noncausal" if self.noncausal else "causal"
            raise ValueError(f"arm {self.arm} packing needs the {kind} slot_lm readout attached")
        self.bundle = bundle
        self.hooks = PackedHooks(_text_model(bundle.model))
        self.capture = HiddenCapture(bundle.model)
        self.slot_ids = bundle.slot_ids[:2]

    def encode(self, rows, case, seed: int | None, augment: bool) -> Packed:
        """Render the case's rows as OneJev does (render_example; seed None = frozen production rendering), check
        that they share one token prefix, tokenize the images once."""
        from qev import readout as ro
        from train import common, mm

        b = self.bundle
        order = label_order(len(case), seed)
        idx = [case[j] for j in order]
        exs = [common.render_example(rows[i], b.template_for(rows[i]), i,
                                     seed=None if seed is None else seed * 7919 + i, augment=augment) for i in idx]
        lay = [ro.token_layout(b.tokenizer, ex.prompt, ex.suffix_start, None) for ex in exs]
        ids0, p0, _ = lay[0]
        for (ids, p, _), i in zip(lay, idx):
            if p != p0 or ids[:p] != ids0[:p0]:
                raise ValueError(f"row {rows[i]['id']}: prefix differs from its case's first row")
            if len(ids) == p:
                raise ValueError(f"row {rows[i]['id']}: empty suffix")
        media = rows[idx[0]].get("media") or []
        inputs, _ = mm.mm_inputs(b.processor, [exs[0].prompt], [media], "cpu")
        full = inputs["input_ids"][0].tolist()
        shift = len(full) - len(ids0)
        if shift != b.counter.media_extra(media) or full[p0 + shift:] != ids0[p0:]:
            raise ValueError(f"case {rows[idx[0]]['meta']['case_id']}: image expansion does not match the counter")
        proc = {k: v for k, v in inputs.items() if k in ("pixel_values", "image_grid_thw")}
        mmt = inputs.get("mm_token_type_ids")
        yes_no = [(ex.labels.index("yes"), ex.labels.index("no")) for ex in exs]
        return Packed(prefix=full[:p0 + shift], blocks=[ids[p:] for ids, p, _ in lay], block_rows=idx,
                      yes_no=yes_no, proc=proc, mm_types=None if mmt is None else mmt[0, :p0 + shift].tolist())

    def length(self, rows, case) -> int:
        """Packed length without loading pixels (frozen rendering; the training permutation does not change it)."""
        from qev import readout as ro
        from train import common

        b = self.bundle
        total = None
        for i in case:
            ex = common.render_example(rows[i], b.template_for(rows[i]), i, seed=None, augment=False)
            ids, p, _ = ro.token_layout(b.tokenizer, ex.prompt, ex.suffix_start, None)
            if total is None:
                total = p + b.counter.media_extra(rows[i].get("media") or [])
            total += len(ids) - p
        return total

    def forward(self, items: Sequence[Packed], device):
        """[N, 2] logits (yes, no) for every block of every item, in item / block order. Leaves the layout set."""
        b = self.bundle
        width = max(it.length for it in items)
        pad = b.tokenizer.pad_token_id
        ids = torch.full((len(items), width), pad, dtype=torch.long)
        att = torch.zeros((len(items), width), dtype=torch.long)
        types = torch.zeros((len(items), width), dtype=torch.long) if items[0].mm_types is not None else None
        ends_r, ends_c = [], []
        for r, it in enumerate(items):
            seq = it.prefix + [t for blk in it.blocks for t in blk]
            ids[r, :len(seq)] = torch.tensor(seq)
            att[r, :len(seq)] = 1
            if types is not None:
                types[r, :len(it.prefix)] = torch.tensor(it.mm_types)
            t = len(it.prefix)
            for blk in it.blocks:
                t += len(blk)
                ends_r.append(r)
                ends_c.append(t - 1)
        inputs = {"input_ids": ids, "attention_mask": att}
        if types is not None:
            inputs["mm_token_type_ids"] = types
        for key in ("pixel_values", "image_grid_thw"):
            parts = [it.proc[key] for it in items if key in it.proc]
            if parts:
                inputs[key] = torch.cat(parts)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        self.hooks.layout = make_layout([len(it.prefix) for it in items], [list(map(len, it.blocks)) for it in items],
                                        width, device, causal=not self.noncausal)
        b.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        hidden = self.capture.pop()
        h = hidden[torch.tensor(ends_r, device=device), torch.tensor(ends_c, device=device)]
        w = b.model.get_output_embeddings().weight
        slots = (h @ w[self.slot_ids].T).float()  # = slot_view(lm_head(h)) for the first two slot letters
        yn = torch.tensor([p for it in items for p in it.yes_no], device=device)
        return torch.stack([slots[torch.arange(len(yn), device=device), yn[:, 0]],
                            slots[torch.arange(len(yn), device=device), yn[:, 1]]], dim=1)

    def clear(self) -> None:
        self.hooks.layout = None
        self.capture.value = None

    def reference(self, rows, case, device):
        """OneJev's own per-row path (train.common.batch_scores, frozen rendering): [K, 2] (yes, no), label order."""
        from train import common

        b = self.bundle
        exs = [common.render_example(rows[i], b.template_for(rows[i]), i, seed=None, augment=False) for i in case]
        sel, _ = common.batch_scores(b, b.model, exs, [rows[i] for i in case], device)
        sel = sel.float()
        return torch.stack([sel[j, ex.labels.index(lab)] for j, ex in enumerate(exs) for lab in YES_NO]).view(-1, 2)


class B4Backend(CBackend):
    """Plain Qwen3.5-4B (F's control) with OneJev's causal slot_lm readout, packed: each label block sees the prefix
    and itself causally, recurrent layers restart from the prefix state = K separate causal prompts (Qwen's native
    mask), the same computation `train.common.batch_scores` does per row (checked by `reference`)."""

    arm = "B4"
    noncausal = False


# ---------------------------------------------------------------------- arm F: Perplexity's isolated layout

@dataclass
class Isolated:
    enc: Any                 # pplx_decider.protocol.Encoded (one sequence, K questions)
    block_rows: list[int]

    @property
    def length(self) -> int:
        return self.enc.length


class FBackend:
    arm = "F"

    def __init__(self, decider, blank: bool = False) -> None:
        if decider.mode != "isolated" or decider.fast is not None:
            raise ValueError("arm F packing needs Decider(mode='isolated', fast=False)")
        self.decider = decider
        self.blank = blank
        self._ranges = (None, None)
        if not RERUN:
            text = decider.backbone.language_model
            for layer, kind in zip(text.layers, text.config.layer_types):
                if kind == "linear_attention":
                    att = layer.linear_attn
                    orig = att.forward.args[0]  # Perplexity wraps: partial(IsolatedQuestions._restarted, forward, att)
                    att.forward = functools.partial(self._fast, orig, att)

    def _fast(self, forward, attention, hidden_states, *args, attention_mask=None, **kwargs):
        """Perplexity's isolated semantics (each later question block starts from the context's final recurrent
        memory) via fast_linear_attn instead of their re-run; no layout or a single question: their stock path."""
        from pplx_decider.model import STATE_SEGMENT

        lay = self.decider.isolation.layout
        if lay is None or not lay.restarts:
            return forward(hidden_states, *args, attention_mask=attention_mask, **kwargs)
        if self._ranges[0] is not lay:
            self._ranges = (lay, ranges(lay.segments, STATE_SEGMENT))
        prefixes, blocks = self._ranges[1]
        return fast_linear_attn(attention, hidden_states, prefixes, blocks)

    def request(self, rows, idx):
        from decision_vlm.score_d1 import images_for

        m = rows[idx[0]]["meta"]
        return {"state": m["context"],
                "questions": {f"L{rows[i]['meta']['label_index']:02d}":
                              {"type": "noul", "instructions": rows[i]["question"]["instructions"]} for i in idx},
                "images": images_for(rows[idx[0]], self.blank)}

    def encode(self, rows, case, seed: int | None, augment: bool = False) -> Isolated:
        idx = [case[j] for j in label_order(len(case), seed)]
        plan = self.decider.encoder.plan(self.request(rows, idx), None, "isolated")
        if len(plan) != 1 or len(plan[0].keys) != len(idx) or any(c != 2 for c in plan[0].counts):
            raise ValueError(f"case {rows[case[0]]['meta']['case_id']}: expected one sequence of {len(idx)} noul questions")
        return Isolated(enc=plan[0], block_rows=idx)

    def length(self, rows, case) -> int:
        return self.encode(rows, case, None).length

    def forward(self, items: Sequence[Isolated], device):
        """[N, 2] logits (yes, no) = Perplexity's (true, false) codes, item / question order. Leaves the layout set."""
        from pplx_decider.model import question_layout
        from pplx_decider.protocol import left_pad

        d = self.decider
        encs = [it.enc for it in items]
        inputs = {k: v.to(device) for k, v in left_pad(encs, d.encoder.pad_id).items()}
        d.isolation.layout = question_layout(encs, inputs["attention_mask"])
        hidden = d.backbone(**inputs, use_cache=False).last_hidden_state
        width = inputs["input_ids"].shape[1]
        rows_ = torch.cat([torch.full((len(e.keys),), i) for i, e in enumerate(encs)]).to(device)
        cols = torch.cat([e.markers + (width - e.length) for e in encs]).to(device)
        z = d.readout(hidden[rows_, cols]).float()
        return torch.stack([z[:, 1], z[:, 0]], dim=1)  # noul options are (false, true)

    def clear(self) -> None:
        self.decider.isolation.layout = None

    def reference(self, rows, case, device):
        """The same questions in Perplexity's `separate` mode (one sequence each): [K, 2] (yes, no), label order."""
        plan = self.decider.encoder.plan(self.request(rows, case), None, "separate")
        out = self.decider.reference_logits(plan)
        return torch.tensor([[q[0][1], q[0][0]] for q in out], device=device)


def bce_brier(z2: torch.Tensor, yes: torch.Tensor, brier_weight: float):
    """OneJev slot_loss over the 2 answers (yes, no): CE + brier_weight * Brier, mean over decisions."""
    tgt = torch.stack([yes, 1 - yes], dim=1)
    logp = torch.log_softmax(z2, dim=-1)
    ce = -(tgt * logp).sum(-1)
    probs = logp.exp()
    brier = ((probs - tgt) ** 2).sum(-1)
    return (ce + brier_weight * brier).mean(), ce.mean(), brier.mean(), probs
