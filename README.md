# Sanskrit → English Neural Machine Translation
Assignment 2 — NLU · Vijender Thakur (G25AIT1188)

Fine-tunes the pre-trained **NLLB-200** model (`facebook/nllb-200-distilled-600M`) on the provided Sanskrit–English data.

## Files
- `Sanskrit_NMT_pretrained.ipynb` — full pipeline (data → fine-tune → evaluate → `submission.csv`)

## Fine-tuned checkpoint
`nllb_model_pre.pt` (~2.4 GB, too large for GitHub) is on Google Drive:
https://drive.google.com/file/d/1mUecEC56YDN9rciqlRmFW6sYkwQes1bT/view?usp=drive_link


## Results (test set)
| BLEU | BERTScore | Inference time | Parameters |
|------|--------------|----------------|------------|
| 0.2247 | 0.5696 | 19.33 s | 615,073,792 |

## Run — full training
Place the six dataset CSVs beside the notebook and run all cells on a GPU (the first cell installs dependencies; restart the runtime once after it). Seeds fixed to 42.

## Run — evaluation only (no training, using the saved model)
On a fresh GPU runtime:
1. Run **cell 1** (installs dependencies) → **restart the runtime when prompted** → run cell 1 again.
2. Run the **setup cells** (config, data loading, base model + tokenizer). These are required — the dataset CSVs must be present, because the data-loading cell creates the dev/test frames used later. Do **not** run the fine-tuning cell.
3. Mount Drive and point to the checkpoint:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   CKPT_PATH = "/content/drive/MyDrive/llm_models/nllb_model_pre.pt"
   ```
   (Or download the checkpoint from the Drive link above and set `CKPT_PATH` to its local path.)

## Pre-trained model disclosure
Fine-tunes `facebook/nllb-200-distilled-600M` on **only the provided dataset**; weights download once and run locally — **no external API calls**. `bert-score` uses `roberta-large` for evaluation only.
