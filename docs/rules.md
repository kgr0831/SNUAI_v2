# SNU AI Challenge 2026 — Task & Rules Reference

> Reference doc for the coding agent. Read this **before** writing any code.
> Source: official site (snuaichallenge.github.io) + organizer baseline notebook.

---

## 1. The Task

Given a **caption (English sentence)** and **4 shuffled image frames**, reorder the
frames into the correct **chronological order** implied by the caption.

- **Input** per sample: one sentence + 4 frames (already shuffled).
- **Output** per sample: a position array (see §5, the format is subtle — read carefully).
- The caption is, in effect, a **time-ordered storyline**. Aligning each frame to its place
  in that storyline is the core skill.

## 2. Evaluation

- Metric: **Exact Match Accuracy**. All 4 positions must be exactly correct.
  One wrong position → the whole sample scores 0. **No partial credit.**
- Public leaderboard uses **70%** of the test set (Public). Final ranking uses 100%
  (Public + Private).
- Random baseline ≈ 1/24 ≈ 4.2%.

## 3. Hard Constraints (these shape every engineering decision)

| Constraint | Detail |
|---|---|
| **Local & offline** | All training/inference must run with **no internet**, on CPU/GPU. |
| **No external commercial API** | ChatGPT / Gemini / Grok etc. are **banned** for training & inference. Allowed for *data preprocessing only*, total cost ≤ **30,000 KRW**, and must be documented. |
| **No external data** | Train only on the provided dataset. Do **not** pull source datasets (e.g. original ActivityNet videos/labels) — that is disqualification. |
| **Model recency** | Open-source models allowed **only if weights were public before 2026-05-31**. (Qwen3-VL, released 2025-09, is eligible.) |
| **No ensembling** | Combining outputs of **multiple models** is banned. Also banned: splitting the dataset, fine-tuning the *same* model multiple ways, and combining those outputs. |
| **No generative augmentation** | Do not create/alter data with generative models. Plain augmentation of provided data (e.g. reordering frames) is fine. |
| **Allowed** | Quantization, LoRA, Chain-of-Thought, multi-turn, and **Test-Time Augmentation / self-consistency (same single model, run multiple times)**. |
| **Inference time** | Full test set must finish inference within **24 hours** in the validation env. |
| **Hardware (final)** | Must run on a **single NVIDIA RTX 3090 (24GB VRAM)**. |
| **Total size** | Model code + weights combined ≤ **80 GB**. |
| **Submissions** | **2 per day** on the leaderboard. |

**Single-agent rule of thumb:** exactly **one model** (one set of weights) is the "participant."
We may run that one model many times (different steps, shuffled inputs, sampling) and take a
majority vote — that is allowed. We may **not** stand up several different models and combine
their answers.

Validation server spec: 2× AMD EPYC 7502 (32-core), 512 GB RAM, RTX 3090, CUDA 12.4.

## 4. Data Format (confirmed from baseline notebook)

- `test.csv` columns: `Id`, `Sentence`, `Input_1`, `Input_2`, `Input_3`, `Input_4`.
  - `Input_1..4` are the 4 frame filenames, **already in shuffled order**.
- Images live at `{DATA_DIR}/test/{Id}/{filename}`.
- Test set size: **819 samples**. Captions are **English**.
- A training split with ground-truth labels is provided separately (use it to build a
  **local validation set** — do not confirm its exact columns from this doc; inspect it at runtime).

## 5. Submission Format & the Conversion Trap ⚠️

`submission.csv` columns: `Id`, `Answer`.
`Answer` is a **stringified Python list** of 4 integers.

The trap: the model reasons about the **chronological order of image labels**, but the
submission expects the **position of each input frame**. These are inverse mappings.

- Let `order` = list of image labels (1–4) in correct chronological order.
  e.g. `order = [4, 2, 1, 3]` means "the 1st scene in time is Input frame 4, then frame 2, …".
- Convert to the submission `Answer` where `Answer[i]` = the temporal rank (1–4) of Input frame `i+1`:

```python
answer = [0, 0, 0, 0]
for rank, image_num in enumerate(order):   # rank = 0..3
    answer[image_num - 1] = rank + 1
# order = [4, 2, 1, 3]  ->  answer = [3, 2, 4, 1]
```

This exact conversion is in the baseline's `parse_model_output`. **Reuse it verbatim** —
do not reinvent it. Our job is to produce a reliable `order`; the conversion is solved.

**Parse-failure note:** the baseline falls back to `[1, 2, 3, 4]` when it can't parse output.
That fallback is effectively a 0-score guess, so **robust output parsing is worth real points** —
minimize fallbacks, log every one.

## 6. Timeline

- Registration deadline: **2026-07-17** (team is locked at registration).
- Preliminary (online): 2026-06-29 – 2026-07-24.
- Finals (offline presentation): 2026-08-07.

## 7. Scoring Rubric (Finals, /100)

| Item | Points |
|---|---|
| Preliminary score (test accuracy + report: logic, efficiency, originality) | 40 |
| Data utilization (preprocessing & usage strategy) | 15 |
| Model design & training methodology | 15 |
| Optimization methodology (perf under inference constraints) | 10 |
| Resource efficiency (memory use, latency) | 10 |
| Build cost (compute for training, preprocessing incl. API cost) | 10 |

~30 points are efficiency-related (optimization + resource + cost). Accuracy still dominates
via the 40-point preliminary block. Both matter.

## 8. Reproducibility (required from top-16 teams)

- Submit training + inference code (`.py`), final weights, and a report (≤ A4 5 pages, MS Word).
- README required; **relative paths only**; **UTF-8** encoding; must run without error.
- State OS, hardware, and library versions. Inference code must be a separate script that
  loads the submitted weights.
- Total model (code + weights) ≤ 80 GB.

## 9. When unsure

If eligibility of a model/technique is unclear, ask organizers via the Kaggle Discussion tab
**before** relying on it.
