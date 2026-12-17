# Decision readouts for medical vision-language models

**Should a vision-language model answer a medical multiple-choice question by *writing* the answer, or by *reading out* a probability for each option in one forward pass? And does a model pre-trained to make decisions give you a better starting point?**

A controlled study across ten medical image classification datasets and two multi-label datasets from the FLARE 2026 Task 3 (2D) challenge data: ultrasound, mammography, dermoscopy, microscopy, retinal photography, dental X-ray and clinical photographs. This repository holds the code, the result files, the statistics and every figure.

**Taha Sabir** · independent study, run at the BioMedIA Lab, MBZUAI

> **Status: ongoing.** Experiments are still running, starting with a matched generative control and a latency benchmark ([next steps](#next-steps)). I am open to collaboration. If you work on medical VLMs, calibration or decision models, reach out at [sabita01@gettysburg.edu](mailto:sabita01@gettysburg.edu).

---

## Summary

Seven fine-tuned setups, one shared training set, and one untouched holdout of 1,689 questions. The main arms have three seeds, and every comparison has a seed-aware paired bootstrap interval.

1. **A 4B decision readout matches a 9B generative model.** Qwen3.5-4B with a decision readout reaches 0.710–0.721 balanced accuracy against 0.724 for the 9B generative baseline, with no paired interval excluding zero. It has less than half the parameters and returns a probability for every option in one forward pass instead of a decoding loop.
2. **On multi-label findings, the decision readout scores higher.** It gains +0.028 micro-F1 over the generative baseline (95% CI +0.007 to +0.050, three seeds each) and gives a well-ranked probability for each finding (AUROC 0.89–0.90). The baseline used a different training recipe, so a matched generative control is the next experiment ([Limitations](#limitations)).
3. **One temperature calibrates every model.** Fine-tuning leaves every arm overconfident (ECE 0.12–0.15). A single temperature fitted on validation brings all of them to 0.07–0.09. The generative model, read out as option probabilities, calibrates as well as the decision models.
4. **Confidence is a reliable abstention signal.** Answering only the 50% most confident questions lifts accuracy from about 0.79 to 0.93 in every arm, the operating point a clinical triage tool would use.
5. **Decision pre-training is a zero-shot advantage.** The best decision-pre-trained model leads plain Qwen3.5-9B zero-shot (0.525 vs. 0.464 balanced accuracy). After the same fine-tune, every Qwen-based arm lands within 0.03 (0.710–0.740). Pre-trained decision checkpoints are the right choice when you cannot fine-tune; when you can, the plain base model does as well.

In practice, a 4B decision readout gives the accuracy of a 9B generative model, plus a full, calibratable probability vector from a single forward pass per question.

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
- [Next steps](#next-steps)
- [Reproducing the study](#reproducing-the-study)
- [Repository layout](#repository-layout)
- [Acknowledgments](#acknowledgments)
- [Citation and license](#citation-and-license)

---

## The question

A generative VLM answers a multiple-choice question by producing text: a letter, or a class name. This works, but it gives no reliable probability for each option, and it needs a decoding loop. A **decision readout** instead restricts the model's output to the listed options and reads a softmax over them at a single position. You get a full distribution over the options from one forward pass, and you can train it directly with a proper scoring rule (cross-entropy plus Brier).

Clinical questions usually have a fixed set of answers, so this format fits them naturally. A new family of open **decision models** is pre-trained this way at scale: elephant-1, Valen-Decision, pplx-decider-flash and LiquidAI d1. They are trained on general decision data, not on medical images. Two questions follow for medical imaging:

- **Format:** with the same base model and data, does a decision readout beat a generative answer once you fine-tune?
- **Starting point:** does a decision-pre-trained checkpoint beat a plain base model with the same architecture, given the same fine-tune?

## Setup

### Data

All questions come from the public [FLARE 2026 Task 3 2D](https://huggingface.co/datasets/FLARE-MedFM/FLARE-MLLM-2D) training release. I used the internal splits built for our first-place MICCAI FLARE 2026 entry ([code](https://github.com/TahaSabir0/FLARE26-Hexapus), [paper](https://arxiv.org/abs/2610.19901)). The split is at image level (all questions on one image stay together), stratified by dataset and task, with seed 1337. Ten percent is held out (`true_test`), and nothing in this study trains or selects on it. Endoscopy is excluded.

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

Every arm trains on the **same rows** (first four images per question, each capped at 768² pixels), for three epochs. Names say the output format (Gen or Dec), the size and, where it differs from plain Qwen3.5, the starting checkpoint. The script ID is the argument the `jobs/` scripts take.

| Arm | Script ID | Starting weights | Output | Seeds (cls / ML) |
|---|---|---|---|---|
| **Gen-9B** | A | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | **generative**: token cross-entropy on the answer text; scored by greedy decoding | 3 / 3 |
| **Gen-9B-readout** | A′ | Gen-9B's adapters | Gen-9B read out as a decision model: softmax over log p(option text) | 3 / – |
| **Dec-9B** | B | Qwen/Qwen3.5-9B | decision readout | 1 / – |
| **Dec-9B-elephant** | C | [baselabs/elephant-1](https://huggingface.co/baselabs/elephant-1) (decision-pre-trained Qwen3.5-9B) | decision readout, block-bidirectional mask | 1 / 1 |
| **Dec-9B-Valen** | E | [Valen-Team/Valen-Decision-1.5-9B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B) | decision readout via its own head | 1 / – |
| **Dec-4B** | B4 | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | decision readout | 3 / 3 |
| **Dec-4B-pplx** | F | [perplexity-ai/pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (decision-pre-trained Qwen3.5-4B) | decision readout | 3 / 3 |
| **Dec-2B-d1** | D | [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) (not Qwen) | decision readout | 1 / – |

The design isolates each factor. **Dec-9B vs. Dec-9B-elephant vs. Dec-9B-Valen** compares three starting points on the same 9B architecture. **Dec-4B vs. Dec-4B-pplx** compares a plain and a decision-pre-trained 4B model, with three seeds each. **Gen-9B-readout vs. everything** compares formats. Gen-9B-readout is Gen-9B itself: its argmax reproduces Gen-9B's generated answers exactly (0.724 balanced accuracy either way), and it exists to give the generative model probabilities so it can be compared on calibration.

**Decision recipe (all Dec arms):** LoRA r32 / α64 / dropout 0.05 on every language-model projection (including the Gated DeltaNet layers), bf16 base. AdamW β = (0.9, 0.95), no weight decay, cosine schedule with 3% warm-up, gradient clipping at 1.0, about 8 rows per step. Loss: cross-entropy + 1.0 × Brier, on the softmax restricted to the option slots. Option order is shuffled during training. Each model uses its native attention mask and readout, through elephant-1's open trainer ([OneJev](https://github.com/OmniJev/OneJev) at `81ce62f` + elephant-1's `serve.patch`). The learning rate (2e-5 vs. 1e-4) and the number of epochs were chosen on validation (see the [recipe sweep](#7-recipe-sweep-validation-only)).

**Multi-label:** each case becomes one yes/no decision per candidate label. All of them share the image state, and a packed layout scores every label of a case in one sequence. A label is predicted when P(yes) ≥ 0.5, with at least one label per case.

**Generative baseline (Gen-9B):** LLaMA-Factory 0.9.5 QLoRA (4-bit NF4 base), r8 / α16 / dropout 0.05 on every language-model linear layer, vision tower and projector frozen. Learning rate 2e-4, 3 epochs, batch 1 × 8 accumulation, the same bare prompt and the same 768² image cap. This is the recipe of our FLARE entry; it differs from the decision recipe (see [Limitations](#limitations)).

### Evaluation protocol

- **Selection only on `validation-public`:** learning rate, one temperature T per run, and whether to apply a prior correction. The headline metric is always the plain argmax, because the validation set lacks 4 of the 10 datasets.
- **Holdout scored once** per finished arm, with the FLARE scorer ([`flare_eval/`](flare_eval)): balanced accuracy per dataset, then the unweighted macro over datasets. For multi-label: micro-F1 per dataset, then the macro.
- **Calibration:** 10-bin top-label ECE, Brier and NLL, raw and at the validation-fitted T.
- **Uncertainty:** a seed-aware paired bootstrap with 5,000 replicates. Each replicate resamples the holdout questions within each dataset (the same draw for every arm) and resamples each arm's seeds. Arms with one seed carry no seed noise in their intervals and are marked `*`. Before any statistic is computed, the vectorised metrics are checked against the FLARE scorer's own functions on every run.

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

Zero-shot, two of the four decision-pre-trained models beat plain Qwen3.5-9B. Every model drops to near chance (≈0.30) when the images are blanked, so they do read the image. After fine-tuning the ranking reshuffles: elephant-1, below plain Qwen zero-shot, ends up highest. The zero-shot and fine-tuned numbers come from different question sets (the probe set sits inside the training pool), so read the figure as a change in rankings, not as a gain measured on one set.

### 2. Single-label classification

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig2_classification_dark.png">
  <img alt="Dot plot of holdout balanced accuracy with 95% intervals for seven arms. All Qwen-based arms are between 0.710 and 0.740 with overlapping intervals; d1-2B is lower at 0.676." src="results/figures/fig2_classification_light.png" width="640">
</picture>
</p>

| Arm | Seeds | Holdout BA (mean) | Seed SD | 95% CI | Validation BA |
|---|---:|---:|---:|---|---:|
| Gen-9B (as Gen-9B-readout) | 3 | 0.724 | 0.010 | [0.698, 0.764] | 0.707 |
| Dec-9B | 1 | 0.727 | | [0.700, 0.765]\* | 0.712 |
| Dec-9B-elephant | 1 | **0.740** | | [0.717, 0.780]\* | 0.725 |
| Dec-9B-Valen | 1 | 0.727 | | [0.703, 0.767]\* | 0.711 |
| Dec-4B | 3 | 0.710 | 0.008 | [0.685, 0.747] | 0.710 |
| Dec-4B-pplx | 3 | 0.721 | 0.005 | [0.693, 0.760] | 0.712 |
| Dec-2B-d1 | 1 | 0.676 | | [0.650, 0.711]\* | 0.662 |

<details>
<summary><b>Per-dataset holdout balanced accuracy</b> (seed mean; best per row in bold)</summary>

| Dataset | Gen-9B | Dec-9B | Dec-9B-elephant | Dec-9B-Valen | Dec-4B | Dec-4B-pplx | Dec-2B-d1 |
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
| Dec-4B-pplx − Dec-4B, classification (3 vs. 3 seeds) | decision pre-training, 4B | +0.011 | [−0.006, +0.030] |
| Dec-9B-elephant − Dec-9B, classification\* | decision pre-training, 9B (elephant-1) | +0.013 | [−0.009, +0.038] |
| Dec-9B-Valen − Dec-9B, classification\* | decision pre-training, 9B (Valen) | +0.000 | [−0.021, +0.024] |
| Dec-9B − Gen-9B, classification\* | format, 9B | +0.002 | [−0.019, +0.022] |
| Dec-4B-pplx − Gen-9B, classification (3 vs. 3) | format + size + pre-training | −0.004 | [−0.027, +0.018] |
| Dec-4B − Gen-9B, classification (3 vs. 3) | format + size | −0.015 | [−0.039, +0.008] |
| Dec-2B-d1 − Gen-9B, classification\* | a non-Qwen 2B model | **−0.049** | [−0.079, −0.022] |
| Dec-4B-pplx − Dec-4B, multi-label (3 vs. 3) | decision pre-training, 4B | −0.002 | [−0.014, +0.012] |
| Dec-4B − Gen-9B, multi-label (3 vs. 3) | format (4B decision vs. 9B generative) | **+0.028** | [+0.007, +0.050] |
| Dec-4B-pplx − Gen-9B, multi-label (3 vs. 3) | format + pre-training | **+0.026** | [+0.006, +0.047] |
| Dec-9B-elephant − Gen-9B, multi-label\* | format, 9B | **+0.024** | [+0.004, +0.044] |

### 4. Multi-label findings

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig4_multilabel_dark.png">
  <img alt="Per-dataset micro-F1. Chest X-ray: generative 0.560, decision arms 0.565 to 0.576. Periapical: generative 0.668, decision arms 0.707 to 0.713." src="results/figures/fig4_multilabel_light.png" width="820">
</picture>
</p>

| Arm | Seeds | chestdr | periapical | **Macro micro-F1** | 95% CI | AUROC of P(yes) | ECE raw → T |
|---|---:|---:|---:|---:|---|---:|---|
| Gen-9B | 3 | 0.560 | 0.668 | 0.614 | [0.588, 0.639] | n/a (no probabilities) | n/a |
| Dec-9B-elephant | 1 | 0.565 | 0.710 | 0.638 | [0.612, 0.663]\* | 0.901 | 0.052 → 0.034 |
| Dec-4B | 3 | 0.576 | 0.707 | **0.641** | [0.615, 0.666] | 0.893 | 0.037 → 0.021 |
| Dec-4B-pplx | 3 | 0.567 | 0.713 | 0.640 | [0.615, 0.664] | 0.897 | 0.042 → 0.023 |

A 4B model with a decision readout scores above the 9B generative baseline on multi-label findings and gives a calibrated probability for each finding (AUROC ≈ 0.89–0.90, ECE 0.02–0.03 after temperature). Most of the gain is on the dental periapical set (+0.04). Tuning the yes/no threshold on validation instead of using 0.5 barely changes F1 (0.642–0.645), so the 0.5 default is already close to optimal.

### 5. Calibration

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig5_calibration_dark.png">
  <img alt="Reliability diagrams for the generative baseline, Qwen3.5-4B and pplx-flash 4B. Raw probabilities sit below the diagonal (overconfident, ECE about 0.12). After one temperature the curves follow the diagonal (ECE 0.07 to 0.09)." src="results/figures/fig5_calibration_light.png" width="760">
</picture>
</p>

| Arm | Validation T | ECE raw | ECE at T | Brier at T | NLL at T |
|---|---:|---:|---:|---:|---:|
| Gen-9B-readout | 1.74–1.78 | 0.120 | **0.070** | 0.282 | **0.537** |
| Dec-9B | 1.78 | 0.133 | **0.069** | 0.287 | 0.561 |
| Dec-9B-elephant | 2.05 | 0.133 | 0.071 | **0.280** | 0.546 |
| Dec-9B-Valen | 2.00 | 0.127 | 0.078 | 0.287 | 0.552 |
| Dec-4B | 1.63 | 0.121 | 0.088 | 0.304 | 0.591 |
| Dec-4B-pplx | 1.59–1.66 | 0.120 | 0.089 | 0.299 | 0.584 |
| Dec-2B-d1 | 1.66 | 0.149 | 0.092 | 0.348 | 0.673 |

Every fine-tuned model is overconfident (T > 1.5), and the overconfidence comes from fine-tuning rather than from the output format: three epochs raise validation ECE from 0.081 to 0.127 for Dec-9B-elephant while accuracy rises, and a Brier term in the loss does not prevent it. One global temperature removes about half of the calibration error in every arm; the one exception is the small bone_marrow set, where it hurts some arms. Per-dataset temperatures are the natural refinement once a validation set covers all ten datasets; the public one covers six.

### 6. Selective prediction

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig6_selective_prediction_dark.png">
  <img alt="Accuracy among the most confident questions as coverage falls from 100% to 20%. All three curves overlap, rising from about 0.79 to 0.93 at 50% coverage and 0.96 at 20%." src="results/figures/fig6_selective_prediction_light.png" width="640">
</picture>
</p>

| Arm | AUROC (right vs. wrong) | AURC ↓ | Accuracy at 100% | at 80% | at 50% |
|---|---:|---:|---:|---:|---:|
| Gen-9B-readout | 0.819 | 0.084 | 0.798 | 0.866 | 0.931 |
| Dec-9B | 0.812 | 0.085 | 0.796 | 0.870 | 0.931 |
| Dec-9B-elephant | 0.783 | **0.081** | **0.810** | **0.871** | **0.934** |
| Dec-9B-Valen | 0.786 | 0.085 | 0.805 | 0.867 | 0.931 |
| Dec-4B | 0.817 | 0.091 | 0.786 | 0.856 | 0.931 |
| Dec-4B-pplx | 0.812 | 0.090 | 0.794 | 0.860 | 0.931 |
| Dec-2B-d1 | 0.789 | 0.123 | 0.749 | 0.807 | 0.890 |

Confidence separates right from wrong answers well (AUROC ≈ 0.8): dropping the least confident half of the questions removes most errors, and down to 20% coverage accuracy reaches about 0.96. The ranking quality is the same across formats; no AURC difference between arms has an interval that excludes zero (for example Dec-4B-pplx − Gen-9B-readout +0.007 [−0.006, +0.020]). Accuracy here is pooled over questions, so it is higher than balanced accuracy.

### 7. Recipe sweep (validation only)

Dec-9B-elephant, seed 1337, scored on `validation-public` only. The holdout was not touched.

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

- **Use a decision readout for fixed-answer clinical questions.** It matches generative accuracy at half the model size, returns a calibratable probability for every option in one forward pass, and on multi-label findings it scores higher while giving a per-finding probability that can be thresholded for each clinical use.
- **Calibrate after fine-tuning, whatever the format.** Overconfidence comes from the fine-tune, not the output format, and one temperature fitted on validation data brings ECE under 0.09 for every model.
- **Use confidence to abstain.** In every arm, deferring the least confident half of the questions to a clinician raises accuracy on the rest from about 0.79 to 0.93.
- **Pick the starting checkpoint by your budget.** Decision pre-training buys a real zero-shot advantage. With a few epochs of labelled medical data, the plain base model catches up at both 9B and 4B, so the base model is enough when you can fine-tune. Whether the advantage persists when labels are scarce is the open question.

## Limitations

- **The generative baseline uses a different recipe.** Gen-9B is our FLARE recipe: a 4-bit QLoRA (r8, lr 2e-4, linear decay) with LLaMA-Factory. The decision arms use bf16 LoRA (r32, lr 1e-4, cosine), CE + Brier and option shuffling. So the format contrasts also include the recipe, and at 4B the model size. A matched generative arm (same trainer, rows and recipe as Dec-4B) is the next experiment, and the multi-label claim depends on it most.
- **Uneven seeds.** The 9B decision arms, Dec-2B-d1 and the 9B multi-label arm have one seed, so their intervals leave out seed variance (about 0.005–0.010 BA here). The 9B pre-training contrasts are indicative; the 4B ones have three seeds each.
- **One benchmark, one model family.** All but one arm are Qwen3.5. The only non-Qwen model (d1-2B) is also the smallest, so its gap mixes family and size.
- **Small datasets.** Several holdout datasets have 52–111 questions, so per-dataset conclusions are noisy; the headline numbers are macro averages over ten datasets.
- **Selection set coverage.** `validation-public` covers 6 of the 10 classification datasets and only one multi-label dataset. Temperature and hyperparameters were chosen on that subset.
- **Latency is not benchmarked.** The single forward pass follows from the design; a matched wall-clock comparison is the next measurement.
- **Label-scarce regime not tested.** Whether decision pre-training helps with 1–10% of the training labels is open.

## Next steps

This is an active study. In progress:

- **A matched generative control.** A generative Qwen3.5-4B trained with exactly the Dec-4B recipe, to isolate the format effect, especially on multi-label findings.
- **A latency benchmark.** Wall-clock time per question for decision readouts and generative decoding on the same GPU.
- **The label-scarce regime.** Whether decision pre-training keeps its zero-shot advantage with 1–10% of the training labels.

Collaborations, suggestions and pull requests are welcome. Open an issue or email [sabita01@gettysburg.edu](mailto:sabita01@gettysburg.edu).

## Reproducing the study

Training needs one recent NVIDIA GPU (the runs here used a 96 GB card; a 9B arm takes about 6 h for 3 epochs, a 4B arm about 4.5 h). The statistics and figures run on CPU from the result files shipped in this repository.

**Rebuild the figures and statistics from the shipped results (CPU):**

```bash
pip install -r requirements-analysis.txt
python -m decision_vlm.make_figures                     # results/figures/ from results/summary.json + paper_stats.json
python -m pytest tests                         # parser and layout unit tests (torch needed for one)
```

**From scratch:**

```bash
# 0. working directory for models, decks and runs (kept outside the repo)
export WORKDIR=/path/to/workdir && cd "$WORKDIR"

# 1. environment: OneJev @81ce62f + elephant-1's serve.patch, torch 2.8 / cu128 (see env/)
bash /path/to/repo/env/setup_env.sh            # arms B, C, B4 (+ env/setup_env_{valen,pplx,d1}.sh for E, F, D)
bash /path/to/repo/env/get_qwen35_4b.sh        # Qwen3.5-4B at the revision pplx-flash names as its base

# 2. data: FLARE 2026 Task 3 2D + the frozen internal splits
#    (build with data/build_splits.py from github.com/TahaSabir0/FLARE26-Hexapus, seed 1337,
#     then export the cls / multi-label decks with its training/export_deck.sh)
export SOURCE_DECKS=/path/to/source_decks VALPUB=/path/to/internal_splits_v2/validation-public-clean.jsonl
source /path/to/repo/env/activate.sh
python -m decision_vlm.build_decks --out "$WORKDIR/data"        # aborts unless every row round-trips through the scorer
python -m decision_vlm.build_decks_ml --out "$WORKDIR/data"
python -m decision_vlm.check --out "$WORKDIR/data/check"        # CPU pre-flight: token lengths, slots, rendered prompts

# 3. train (validation is scored at the end), then score the holdout once
EPOCHS=3 bash jobs/train_arm.sh C 1e-4 1337 0     # arm, lr, seed, GPU index
bash jobs/final_eval.sh dvlm_C_lr1e-4_s1337_ep3 0
EPOCHS=3 bash jobs/train_ml.sh B4 1e-4 1337 0      # multi-label
# other arms: jobs/train_{valen,pplx,d1}.sh, zero-shot probes: jobs/*zeroshot.sh, jobs/probe.sh

# 4. statistics and the shipped result files
python -m decision_vlm.paper_stats --root "$WORKDIR/runs" --out results
python -m decision_vlm.collect_results --root "$WORKDIR/runs" --out results/summary.json
python -m decision_vlm.make_figures
```

Gen-9B-readout (script ID A′; `jobs/aprime.sh`, `decision_vlm/score_aprime.py`) reloads the generative baseline's adapters with its own inference helpers. Point `BASELINE_EVAL`, `BASELINE_ENV` and `BASELINE_RUNS` to that code, environment and those adapters.

## Repository layout

```
decision_vlm/         the study's code (python -m decision_vlm.<module>)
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

## Acknowledgments

The experiments ran on GPUs of the BioMedIA Lab at MBZUAI. The data splits and the generative recipe come from our FLARE 2026 entry with Alberto Montero Molina, Thinh Quang Ly, Veronika Dmitrenko, Mohammad Yaqub and Tausifa Jan Saleem. The decision arms are trained with elephant-1's open trainer (OneJev).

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
