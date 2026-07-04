# Sanskrit → English Neural Machine Translation
Assignment 2 — Natural Language Understanding

## What this is
A Sanskrit→English translation system built by fine-tuning **NLLB-200** (`facebook/nllb-200-distilled-600M`) — Meta's open multilingual model that supports Sanskrit natively — on the provided 10k parallel sentence pairs. Before settling on this, I also built a full Transformer seq2seq from scratch in PyTorch; it topped out around BLEU 0.05 while the fine-tuned model reaches ~0.22, and the report analyzes exactly why transfer learning wins by that much on 10k pairs.

## Contents

| File | Description |
|---|---|
| `Sanskrit_NMT_Final.ipynb` | The complete pipeline: install → load data → load pre-trained model → zero-shot baseline → fine-tune → evaluate (BLEU + BERTScore, dev & test) → timed test inference + `submission.csv` → greedy-vs-beam experiment → private-test cell for in-class evaluation. |
| `submission.csv` | Predicted English translations for the test set (`Source_id, Sentence_en`, UTF-8). |
| `Report.pdf` | Full report: architecture, training procedure, results, examples with error analysis, experiments, discussion, references, disclosure. |

**Fine-tuned checkpoint** (`best_nllb.pt`, ~2.4GB — exceeds GitHub's file limit): [ADD YOUR DRIVE LINK]

**Evaluation-day file:** the last section of `Sanskrit_NMT_Final.ipynb`. On a fresh runtime: run the setup cells (skip zero-shot and fine-tuning), point `CKPT_PATH` at the checkpoint, set `PRIVATE_TEST_SA` to the released file, run — it reloads the trained weights, translates, prints inference time and total parameters, and writes `submission.csv`.

## Results (test set)

| System | BLEU | BERTScore-F1 |
|---|---|---|
| From-scratch Transformer baseline (~8M params) | 0.0475 | 0.2629 |
| **NLLB-200 fine-tuned (submitted, ~615M params)** | **0.2200** | **0.5646** |

## Pre-trained model disclosure (per the assignment rules)
- The submitted system fine-tunes **`facebook/nllb-200-distilled-600M`** on **only the provided dataset**. Weights are downloaded once from HuggingFace and everything runs locally on the GPU — **no external API is called anywhere** in the code.
- The **`bert-score`** package internally uses `roberta-large`, strictly for computing the evaluation metric the assignment specifies.
- The from-scratch baseline described in the report uses no pre-trained components at all.

## How to run
1. Put the six dataset CSVs next to the notebook (filenames are in the `FILES` dict).
2. Run top-to-bottom on a GPU runtime (first cell installs everything; restart the runtime once after it, then rerun). `transformers` is pinned to 4.46.2 on purpose — don't unpin it.
3. ~25 min of fine-tuning on an A100; all metrics, examples, and `submission.csv` come out at the end.

Seeds are fixed (42) for reproducibility.
