# Decision readouts for medical vision-language models

**Should a vision-language model answer a medical multiple-choice question by *writing* the answer, or by *reading out* a probability for each option in one forward pass? And does a model that was pre-trained to make decisions start you off better?**

This repository holds the code, results and statistics for a controlled study of that question. It covers ten medical image classification datasets and two multi-label datasets from the FLARE 2026 Task 3 (2D) challenge data: ultrasound, mammography, dermoscopy, microscopy, retinal photography, dental X-ray and clinical photographs.

Author: Taha Sabir

---

## Summary

I fine-tuned seven vision-language model setups on the same training questions. Each was selected on the same validation set and scored once on the same untouched holdout. The models share the Qwen3.5 family except one (LiquidAI d1-2B). They differ in **output format** (generated answer text vs. a decision readout over the options) and in **starting weights** (a plain base model vs. a model that was already pre-trained as a decision model).

1. **Decision pre-training matters zero-shot, but not after fine-tuning.** Before any training, the best decision-pre-trained model scores 0.525 balanced accuracy, against 0.464 for plain Qwen3.5-9B. After the same fine-tune, every Qwen-based arm lands between 0.710 and 0.740. With three seeds per arm, the 4B decision-pre-trained model beats its plain 4B twin by only +0.011 (95% CI −0.006 to +0.030).
2. **On single-label classification, the format does not change accuracy.** The decision readout ties the generative baseline at both 9B and 4B; no interval excludes zero. **On multi-label findings, the decision arms score higher:** +0.028 micro-F1 over the generative baseline (95% CI +0.007 to +0.050, three seeds each), mostly from the dental dataset. That baseline is 9B and was trained with a different recipe, so this contrast mixes format, recipe and size; a matched generative arm is needed before calling it a format effect (see [Limitations](#limitations)).
3. **Calibration is not specific to the format.** Every arm is overconfident out of the box (ECE ≈ 0.12–0.15). The generative model, read out as option probabilities, is no worse. A single temperature fitted on the validation set brings all of them to about 0.07–0.09. Confidence ranks errors equally well across formats: answering the 50% most confident questions lifts accuracy from about 0.79 to 0.93 in every arm.

So the clear practical advantage of a decision readout is a full probability vector from **one forward pass**, with a 4B model matching the 9B generative one on accuracy. The multi-label gain is promising but not yet isolated from the recipe difference. A decision-pre-trained starting checkpoint is worth using only if you will not fine-tune.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig1_zero_shot_vs_finetuned_dark.png">
  <img alt="Slope chart: zero-shot balanced accuracy of five models (0.375 to 0.525) against their fine-tuned holdout accuracy (0.676 to 0.740). The zero-shot ordering does not survive fine-tuning." src="results/figures/fig1_zero_shot_vs_finetuned_light.png" width="640">
</picture>
</p>

---

## Contents

- [The question](#the-question)
- [Setup](#setup)
- [Results](#results)
- [What this means](#what-this-means)
- [Limitations](#limitations)
- [Reproducing the study](#reproducing-the-study)
- [Repository layout](#repository-layout)
- [Citation and license](#citation-and-license)

---

## The question

A generative VLM answers a multiple-choice question by producing text: a letter, or a class name. This works, but it gives no reliable probability for each option, and it needs a decoding loop. A **decision readout** instead restricts the model's output to the listed options and reads a softmax over them at a single position. You get a full distribution over the options from one forward pass, and you can train it directly with a proper scoring rule (cross-entropy plus Brier).

A new family of open **decision models** is pre-trained this way at scale: elephant-1, Valen-Decision, pplx-decider-flash and LiquidAI d1. These models are trained on general decision data, not on medical images. Two questions follow for medical imaging:

- **Format:** with the same base model and data, does a decision readout beat a generative answer once you fine-tune?
- **Starting point:** does a decision-pre-trained checkpoint beat a plain base model with the same architecture, given the same fine-tune?

## Setup

### Data

All questions come from the public [FLARE 2026 Task 3 2D](https://huggingface.co/datasets/FLARE-MedFM/FLARE-MLLM-2D) training release. I used the internal splits built for our MICCAI FLARE 2026 entry ([code](https://github.com/TahaSabir0/FLARE26-Hexapus), [paper](https://arxiv.org/abs/2610.19901)). The split is at image level (all questions on one image stay together), stratified by dataset and task, with seed 1337. Ten percent is held out (`true_test`), and nothing in this study trains or selects on it. Endoscopy is excluded.

| Surface | Use | Classification | Multi-label |
|---|---|---|---|
| Training pool (A ∪ B halves) | fine-tuning | 15,218 questions, 10 datasets | chestdr, periapical |
| `validation-public` (cleaned) | selection only: learning rate, temperature | 2,210 questions, 6 datasets | chestdr only |
| Internal holdout (`true_test`) | **reported once per finished arm** | 1,689 questions, 10 datasets | 703 cases (388 / 315) |
| Probe set (inside the training pool) | zero-shot probes only | 1,162 questions, 10 datasets | |

| Dataset | Modality | Holdout questions | Options | Images per question |
|---|---|---:|---:|---:|
| BUS-UCLM | breast ultrasound | 52 | 3 | 1 |
| BUSI | breast ultrasound | 62 | 3 | 1 |
| CMMD | mammography | 357 | up to 9 (class names) | 2 views |
| bcn20000 | dermoscopy | 286 | 8 | 1–4 |
| bone_marrow | microscopy | 72 | 11 | 1 |
| dental | dental X-ray | 420 | up to 6 | 1 |
| fundus | retinal photography | 138 | 5 | 1 |
| iugc | intrapartum ultrasound | 131 | 2 | 1 |
| neojaundice | clinical photographs | 60 | 2 | 3 |
| retino | retinal photography | 111 | 5 | 1 |
| chestdr *(multi-label)* | chest X-ray | 388 cases | 20 findings | 1 |
| periapical *(multi-label)* | dental X-ray | 315 cases | 7 conditions | 1 |

### Arms

Every arm trains on the **same rows** (first four images per question, each capped at 768² pixels), for three epochs.

| Arm | Starting weights | Size | Output | Seeds (cls / ML) |
|---|---|---|---|---|
| **A** | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9B | **generative**: token cross-entropy on the answer text; scored by greedy decoding | 3 / 3 |
| **A′** | arm A's adapters | 9B | arm A read out as a decision model: softmax over log p(option text) | 3 / – |
| **B** | Qwen/Qwen3.5-9B | 9B | decision readout | 1 / – |
| **C** | [baselabs/elephant-1](https://huggingface.co/baselabs/elephant-1) (decision-pre-trained Qwen3.5-9B) | 9B | decision readout, block-bidirectional mask | 1 / 1 |
| **E** | [Valen-Team/Valen-Decision-1.5-9B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B) | 9B | decision readout via its own head | 1 / – |
| **B4** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4B | decision readout | 3 / 3 |
| **F** | [perplexity-ai/pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (decision-pre-trained Qwen3.5-4B) | 4B | decision readout | 3 / 3 |
| **D** | [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) (not Qwen) | 2B | decision readout | 1 / – |

The clean comparisons are **B vs C vs E** (same 9B architecture, three starting points), **B4 vs F** (same 4B architecture, plain vs. decision-pre-trained, three seeds each) and **A′ vs everything** (format). A′ is arm A itself: its argmax reproduces A's generated answers exactly (0.724 balanced accuracy either way). It exists to give the generative model probabilities, so it can be compared on calibration.

**Decision recipe (B, C, E, B4, F, D):** LoRA r32 / α64 / dropout 0.05 on every language-model projection (including the Gated DeltaNet layers), bf16 base. AdamW β = (0.9, 0.95), no weight decay, cosine schedule with 3% warm-up, gradient clipping at 1.0, about 8 rows per step. Loss: cross-entropy + 1.0 × Brier, on the softmax restricted to the option slots. Option order is shuffled during training. Each model uses its native attention mask and readout, through elephant-1's open trainer ([OneJev](https://github.com/OmniJev/OneJev) at `81ce62f` + elephant-1's `serve.patch`). The learning rate (2e-5 vs 1e-4) and the number of epochs were chosen on validation (see the [recipe sweep](#7-recipe-sweep-validation-only)).

**Multi-label:** each case becomes one yes/no decision per candidate label. All of them share the image state, and a packed layout scores every label of a case in one sequence. A label is predicted when P(yes) ≥ 0.5, with at least one label per case.

**Generative baseline (A):** LLaMA-Factory 0.9.5 QLoRA (4-bit NF4 base), r8 / α16 / dropout 0.05 on every language-model linear layer, vision tower and projector frozen. Learning rate 2e-4, 3 epochs, batch 1 × 8 accumulation, the same bare prompt and the same 768² image cap. The recipe differs from the decision arms; see [Limitations](#limitations).

### Evaluation protocol

- **Selection only on `validation-public`:** learning rate, one temperature T per run, and whether to apply a prior correction. The headline metric is always the plain argmax, because the validation set lacks 4 of the 10 datasets.
- **Holdout scored once** per finished arm, with the FLARE scorer ([`flare_eval/`](flare_eval)): balanced accuracy per dataset, then the unweighted macro over datasets. For multi-label: micro-F1 per dataset, then the macro.
- **Calibration:** 10-bin top-label ECE, Brier and NLL, raw and at the validation-fitted T.
- **Uncertainty:** a seed-aware paired bootstrap with 5,000 replicates. Each replicate resamples the holdout questions within each dataset (the same draw for every arm) and resamples each arm's seeds. Arms with one seed get no seed noise, so their intervals are too narrow, and they are flagged with `*` throughout. Before any statistic is computed, the vectorised metrics are checked against the FLARE scorer's own functions on every run.

## Results

All numbers below come from [`results/summary.json`](results/summary.json) and [`results/paper_stats.json`](results/paper_stats.json). A readable version of the statistics is in [`results/paper_stats.md`](results/paper_stats.md).

### 1. Zero-shot vs. fine-tuned

| Model | Zero-shot BA (probe set) | Same, blank images | Fine-tuned BA (holdout) |
|---|---:|---:|---:|
| pplx-decider-flash 4B | **0.525** | 0.306 | 0.721 (3 seeds) |
| Valen-Decision 9B | 0.493 | 0.314 | 0.727 |
| Qwen3.5-9B (plain) | 0.464 | 0.298 | 0.727 |
| elephant-1 9B | 0.459 | 0.313 | **0.740** |
| d1-2B | 0.375 | 0.309 | 0.676 |

Zero-shot, two of the four decision-pre-trained models beat plain Qwen3.5-9B. Every model drops to near chance (≈0.30) when the images are blanked, so they do read the image. After fine-tuning, the zero-shot leader (pplx-flash) is mid-pack, and elephant-1, which was below plain Qwen zero-shot, ends up highest. The zero-shot and fine-tuned numbers come from different question sets (the probe set sits inside the training pool). Read the figure as a change in rankings, not as a gain measured on one set.

### 2. Single-label classification

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig2_classification_dark.png">
  <img alt="Dot plot of holdout balanced accuracy with 95% intervals for seven arms. All Qwen-based arms are between 0.710 and 0.740 with overlapping intervals; d1-2B is lower at 0.676." src="results/figures/fig2_classification_light.png" width="640">
</picture>
</p>

| Arm | Seeds | Holdout BA (mean) | Seed SD | 95% CI | Validation BA |
|---|---:|---:|---:|---|---:|
| A′ Qwen3.5-9B, generative | 3 | 0.724 | 0.010 | [0.698, 0.764] | 0.707 |
| B Qwen3.5-9B, decision | 1 | 0.727 | | [0.700, 0.765]\* | 0.712 |
| C elephant-1 9B, decision | 1 | **0.740** | | [0.717, 0.780]\* | 0.725 |
| E Valen-Decision 9B, decision | 1 | 0.727 | | [0.703, 0.767]\* | 0.711 |
| B4 Qwen3.5-4B, decision | 3 | 0.710 | 0.008 | [0.685, 0.747] | 0.710 |
| F pplx-flash 4B, decision | 3 | 0.721 | 0.005 | [0.693, 0.760] | 0.712 |
| D d1-2B, decision | 1 | 0.676 | | [0.650, 0.711]\* | 0.662 |

<details>
<summary><b>Per-dataset holdout balanced accuracy</b> (seed mean; best per row in bold)</summary>

| Dataset | A′ | B | C | E | B4 | F | D |
|---|---:|---:|---:|---:|---:|---:|---:|
| BUS-UCLM | **0.920** | 0.897 | 0.897 | 0.897 | 0.878 | 0.897 | 0.875 |
| BUSI | 0.869 | 0.921 | 0.896 | **0.931** | 0.880 | 0.884 | 0.894 |
| CMMD | 0.486 | 0.465 | **0.510** | 0.426 | 0.457 | 0.471 | 0.405 |
| bcn20000 | 0.561 | 0.552 | 0.612 | **0.628** | 0.555 | 0.537 | 0.483 |
| bone_marrow | 0.688 | 0.611 | 0.659 | **0.695** | 0.617 | 0.608 | 0.503 |
| dental | 0.642 | 0.636 | **0.652** | 0.638 | 0.614 | 0.639 | 0.570 |
| fundus | 0.661 | 0.666 | 0.694 | **0.697** | 0.691 | 0.692 | 0.638 |
| iugc | 0.944 | 0.942 | **0.971** | 0.948 | 0.946 | 0.934 | 0.896 |
| neojaundice | 0.736 | 0.820 | **0.835** | 0.768 | 0.737 | 0.783 | 0.719 |
| retino | 0.737 | 0.756 | 0.670 | 0.641 | 0.723 | 0.761 | **0.776** |

The largest swings are on the small datasets (neojaundice n = 60, bone_marrow n = 72, retino n = 111), where per-dataset winners change between seeds.
</details>

### 3. Paired differences

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig3_paired_differences_dark.png">
  <img alt="Forest plot of paired bootstrap differences. For classification, only d1-2B minus the generative baseline excludes zero (−0.049). For multi-label, the three decision arms minus the generative baseline exclude zero (about +0.025); the pre-training contrast does not." src="results/figures/fig3_paired_differences_light.png" width="820">
</picture>
</p>

| Contrast | What it isolates | Difference | 95% CI |
|---|---|---:|---|
| F − B4, classification (3 vs 3 seeds) | decision pre-training, 4B | +0.011 | [−0.006, +0.030] |
| C − B, classification\* | decision pre-training, 9B (elephant-1) | +0.013 | [−0.009, +0.038] |
| E − B, classification\* | decision pre-training, 9B (Valen) | +0.000 | [−0.021, +0.024] |
| B − A′, classification\* | format, 9B | +0.002 | [−0.019, +0.022] |
| F − A′, classification (3 vs 3) | format + size + pre-training | −0.004 | [−0.027, +0.018] |
| B4 − A′, classification (3 vs 3) | format + size | −0.015 | [−0.039, +0.008] |
| D − A′, classification\* | a non-Qwen 2B model | **−0.049** | [−0.079, −0.022] |
| F-ML − B4-ML, multi-label (3 vs 3) | decision pre-training, 4B | −0.002 | [−0.014, +0.012] |
| B4-ML − A, multi-label (3 vs 3) | format (4B decision vs 9B generative) | **+0.028** | [+0.007, +0.050] |
| F-ML − A, multi-label (3 vs 3) | format + pre-training | **+0.026** | [+0.006, +0.047] |
| C-ML − A, multi-label\* | format, 9B | **+0.024** | [+0.004, +0.044] |

### 4. Multi-label findings

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig4_multilabel_dark.png">
  <img alt="Per-dataset micro-F1. Chest X-ray: generative 0.560, decision arms 0.565 to 0.576. Periapical: generative 0.668, decision arms 0.707 to 0.713." src="results/figures/fig4_multilabel_light.png" width="820">
</picture>
</p>

| Arm | Seeds | chestdr | periapical | **Macro micro-F1** | 95% CI | AUROC of P(yes) | ECE raw → T |
|---|---:|---:|---:|---:|---|---:|---|
| A Qwen3.5-9B, generative | 3 | 0.560 | 0.668 | 0.614 | [0.588, 0.639] | n/a (no probabilities) | n/a |
| C-ML elephant-1 9B | 1 | 0.565 | 0.710 | 0.638 | [0.612, 0.663]\* | 0.901 | 0.052 → 0.034 |
| B4-ML Qwen3.5-4B | 3 | 0.576 | 0.707 | **0.641** | [0.615, 0.666] | 0.893 | 0.037 → 0.021 |
| F-ML pplx-flash 4B | 3 | 0.567 | 0.713 | 0.640 | [0.615, 0.664] | 0.897 | 0.042 → 0.023 |

A 4B model with a decision readout scores above the 9B generative baseline on multi-label findings (that baseline used a different training recipe; see [Limitations](#limitations)), and it gives a calibrated probability for each finding (AUROC ≈ 0.89–0.90). Tuning the yes/no threshold on validation instead of using 0.5 barely changes F1 (0.642–0.645).

### 5. Calibration

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig5_calibration_dark.png">
  <img alt="Reliability diagrams for the generative baseline, Qwen3.5-4B and pplx-flash 4B. Raw probabilities sit below the diagonal (overconfident, ECE about 0.12). After one temperature the curves follow the diagonal (ECE 0.07 to 0.09)." src="results/figures/fig5_calibration_light.png" width="760">
</picture>
</p>

| Arm | Validation T | ECE raw | ECE at T | Brier at T | NLL at T |
|---|---:|---:|---:|---:|---:|
| A′ Qwen3.5-9B, generative | 1.74–1.78 | 0.120 | **0.070** | 0.282 | **0.537** |
| B Qwen3.5-9B | 1.78 | 0.133 | **0.069** | 0.287 | 0.561 |
| C elephant-1 9B | 2.05 | 0.133 | 0.071 | **0.280** | 0.546 |
| E Valen-Decision 9B | 2.00 | 0.127 | 0.078 | 0.287 | 0.552 |
| B4 Qwen3.5-4B | 1.63 | 0.121 | 0.088 | 0.304 | 0.591 |
| F pplx-flash 4B | 1.59–1.66 | 0.120 | 0.089 | 0.299 | 0.584 |
| D d1-2B | 1.66 | 0.149 | 0.092 | 0.348 | 0.673 |

Every fine-tuned model is overconfident (T > 1.5). Three epochs make it worse than one (ECE 0.081 → 0.127 on validation for elephant-1), even though accuracy rises. Training with a Brier term does not prevent this. One global temperature fixes most of it, but it hurts the small bone_marrow set for some arms. Per-dataset temperatures could not be fitted cleanly, because the validation set lacks four datasets.

### 6. Selective prediction

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig6_selective_prediction_dark.png">
  <img alt="Accuracy among the most confident questions as coverage falls from 100% to 20%. All three curves overlap, rising from about 0.79 to 0.93 at 50% coverage and 0.96 at 20%." src="results/figures/fig6_selective_prediction_light.png" width="640">
</picture>
</p>

| Arm | AUROC (right vs. wrong) | AURC ↓ | Accuracy at 100% | at 80% | at 50% |
|---|---:|---:|---:|---:|---:|
| A′ Qwen3.5-9B, generative | 0.819 | 0.084 | 0.798 | 0.866 | 0.931 |
| B Qwen3.5-9B | 0.812 | 0.085 | 0.796 | 0.870 | 0.931 |
| C elephant-1 9B | 0.783 | **0.081** | **0.810** | **0.871** | **0.934** |
| E Valen-Decision 9B | 0.786 | 0.085 | 0.805 | 0.867 | 0.931 |
| B4 Qwen3.5-4B | 0.817 | 0.091 | 0.786 | 0.856 | 0.931 |
| F pplx-flash 4B | 0.812 | 0.090 | 0.794 | 0.860 | 0.931 |
| D d1-2B | 0.789 | 0.123 | 0.749 | 0.807 | 0.890 |

Confidence is useful: dropping the least confident half of the questions removes most errors. But no AURC difference between arms has an interval that excludes zero (for example F − A′ +0.007 [−0.006, +0.020], F − B4 −0.001 [−0.010, +0.009]). Plain accuracy here is pooled over questions, so it is higher than balanced accuracy.

### 7. Recipe sweep (validation only)

Arm C (elephant-1 9B), seed 1337, scored on `validation-public` only. The holdout was not touched.

| Setting | Validation BA | ECE raw | ECE at T |
|---|---:|---:|---:|
| 1 epoch, lr 2e-5 | 0.632 | 0.077 | 0.071 |
| 1 epoch, lr 1e-4 | 0.660 | 0.081 | 0.068 |
| 3 epochs, lr 2e-5 | 0.681 | 0.138 | 0.076 |
| **3 epochs, lr 1e-4 (selected for all arms)** | **0.725** | 0.127 | 0.061 |
| 30% of the data, 3 epochs, lr 1e-4, r32 | 0.644 | 0.155 | 0.064 |
| 30% of the data, 3 epochs, lr 1e-4, r64 | 0.646 | 0.141 | 0.064 |
| 30% of the data, 3 epochs, lr 2e-4, r32 | 0.601 | 0.095 | 0.063 |

LoRA rank does not matter (r32 = r64), and the full training set is worth about +0.08.

## What this means

- **For a fixed fine-tuning budget, pick the base model, not the decision-pre-trained variant.** The zero-shot advantage of decision pre-training is real but small, and after a few epochs on labelled medical data it is gone, at 9B and at 4B. Whether it still helps when labelled data is scarce is the one regime not tested here.
- **For single-answer questions, the output format is a deployment choice, not an accuracy choice.** Nine of the ten classification datasets already answer with a single letter, so a generative model's token cross-entropy on that letter is already close to a softmax over the options. The decision readout's practical gain is a full, calibratable probability vector without a decoding loop, and the same accuracy from a 4B model as from the 9B generative model.
- **For multi-label findings, the decision readout looks better, pending a matched control.** Asking one yes/no question per finding, with a shared image state, avoids under- and over-listing findings in free text, and it gives a probability per finding that can be thresholded per clinical use. The +0.028 micro-F1 gain is measured against a generative baseline trained with a different recipe, so it is not yet a clean format effect.
- **Calibrate after fine-tuning, whatever the format.** Overconfidence comes from the fine-tune, not from the output format, and a single temperature fixed on validation data is enough to bring ECE under 0.09.

## Limitations

- **The generative baseline uses a different recipe.** Arm A is a 4-bit QLoRA (r8, lr 2e-4, linear decay) with LLaMA-Factory; the decision arms use bf16 LoRA (r32, lr 1e-4, cosine), CE + Brier and option shuffling. So "format" in the A vs. decision contrasts also includes the recipe, and at 4B the model size. A matched generative arm (same trainer, rows and recipe as B4) is the most important missing control, especially for the multi-label claim.
- **Uneven seeds.** The 9B decision arms (B, C, E), D and C-ML have one seed; their intervals leave out seed variance, which is about 0.005–0.010 BA here. The 9B pre-training contrasts (C − B, E − B) are therefore suggestive at best.
- **One benchmark, one model family.** All but one arm are Qwen3.5. The only non-Qwen model (d1-2B) is also the smallest, so its gap mixes family and size.
- **Small datasets.** Several holdout datasets have 52–111 questions, so per-dataset conclusions are noisy.
- **Selection set coverage.** `validation-public` covers 6 of the 10 classification datasets and only one multi-label dataset. Temperature and hyperparameters were chosen on that subset.
- **Efficiency was not measured.** The one-forward-pass advantage is inherent in the design but not benchmarked here (no matched latency test).
- **Label-scarce regime not tested.** Whether decision pre-training helps with 1–10% of the training labels is open.

## Reproducing the study

Training needs one recent NVIDIA GPU (the runs here used a 96 GB card; a 9B arm takes about 6 h for 3 epochs, a 4B arm about 4.5 h). The statistics and figures run on CPU from the result files shipped in this repository.

**Rebuild the figures and statistics from the shipped results (CPU):**

```bash
pip install -r requirements-analysis.txt
python -m imj.make_figures                     # results/figures/ from results/summary.json + paper_stats.json
python -m pytest tests                         # parser and layout unit tests (torch needed for one)
```

**From scratch:**

```bash
# 0. working directory for models, decks and runs (kept outside the repo)
export IMJ=/path/to/workdir && cd "$IMJ"

# 1. environment: OneJev @81ce62f + elephant-1's serve.patch, torch 2.8 / cu128 (see env/)
bash /path/to/repo/env/setup_env.sh            # arms B, C, B4 (+ env/setup_env_{valen,pplx,d1}.sh for E, F, D)
bash /path/to/repo/env/get_qwen35_4b.sh        # Qwen3.5-4B at the revision pplx-flash names as its base

# 2. data: FLARE 2026 Task 3 2D + the frozen internal splits
#    (build with data/build_splits.py from github.com/TahaSabir0/FLARE26-Hexapus, seed 1337,
#     then export the cls / multi-label decks with its training/export_deck.sh)
export SOURCE_DECKS=/path/to/source_decks VALPUB=/path/to/internal_splits_v2/validation-public-clean.jsonl
source /path/to/repo/env/activate.sh
python -m imj.build_decks --out "$IMJ/data"        # aborts unless every row round-trips through the scorer
python -m imj.build_decks_ml --out "$IMJ/data"
python -m imj.check --out "$IMJ/data/check"        # CPU pre-flight: token lengths, slots, rendered prompts

# 3. train (validation is scored at the end), then score the holdout once
EPOCHS=3 bash jobs/train_arm.sh C 1e-4 1337 0     # arm, lr, seed, GPU index
bash jobs/final_eval.sh imj_C_lr1e-4_s1337_ep3 0
EPOCHS=3 bash jobs/train_ml.sh B4 1e-4 1337 0      # multi-label
# other arms: jobs/train_{valen,pplx,d1}.sh, zero-shot probes: jobs/*zeroshot.sh, jobs/probe.sh

# 4. statistics and the shipped result files
python -m imj.paper_stats --root "$IMJ/runs" --out results
python -m imj.collect_results --root "$IMJ/runs" --out results/summary.json
python -m imj.make_figures
```

Arm A′ (`jobs/aprime.sh`, `imj/score_aprime.py`) reloads the generative baseline's adapters with its own inference helpers. Point `BASELINE_EVAL`, `BASELINE_ENV` and `BASELINE_RUNS` to that code, environment and those adapters.

## Repository layout

```
imj/                  the study's code (python -m imj.<module>; imj is the project's working name)
  options.py            FLARE question -> stem + options + gold, and back to the scorer's answer string
  build_decks*.py       source decks -> decision-trainer rows; every row must round-trip exactly
  multilabel.py         one yes/no row per candidate label; packed.py scores all labels of a case in one sequence
  patches.py            768² image cap identical to the baseline's; blank-image mode
  train*.py, score*.py  training and scoring per model family (Qwen/elephant-1, Valen, pplx-flash, d1, multi-label)
  score_aprime.py       generative adapters read out as option probabilities (A′)
  metrics*.py           balanced accuracy / micro-F1 with the FLARE scorer; ECE, Brier, NLL; temperature selection
  bootstrap.py, paper_stats.py   seed-aware paired bootstrap, selective prediction, per-dataset calibration
  collect_results.py, make_figures.py   results/summary.json and every figure in this README
flare_eval/           FLARE 2026 Task 3 scorer (from FLARE26-Hexapus, Apache-2.0)
env/                  environment builds and activation (pinned revisions)
jobs/                 training / evaluation / probe scripts with every hyperparameter pinned
tests/                unit tests (option parser, multi-label round-trip, packed attention masks)
results/              summary.json, paper_stats.{json,md}, figures/ (light and dark)
```

No model weights, images or dataset files are included. Predictions are summarised in `results/`; the FLARE data must be downloaded from its source under its own terms.

## Citation and license

```bibtex
@misc{sabir2026decisionreadouts,
  author       = {Taha Sabir},
  title        = {Decision Readouts for Medical Vision-Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/TahaSabir0/decision-vlm-medical}}
}
```

Code is released under the Apache License 2.0 ([LICENSE](LICENSE)). The models used are the property of their authors and are used under their own licenses: Qwen3.5 (Alibaba Qwen), elephant-1 (baselabs), Valen-Decision-1.5 (Valen Team), pplx-decider-flash (Perplexity AI) and d1 (LiquidAI). The data is from the FLARE 2026 challenge organisers.
