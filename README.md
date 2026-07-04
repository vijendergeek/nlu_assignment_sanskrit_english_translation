# Sanskrit → English Neural Machine Translation
Assignment 2 — NLU · Vijender Thakur (G25AIT1188)

Fine-tunes the pre-trained **NLLB-200** model (`facebook/nllb-200-distilled-600M`) on the provided Sanskrit–English data.

## Files
- `Sanskrit_NMT_pretrained.ipynb` — full pipeline (data → fine-tune → evaluate → `submission.csv`)


## Results (test set)
| BLEU | BERTScore-F1 | Inference time | Parameters |
|------|--------------|----------------|------------|
| 0.2247 | 0.5696 | 19.33 s | 615,073,792 |

## Run
Place the six dataset CSVs beside the notebook and run all cells on a GPU (the first cell installs dependencies; restart the runtime once after it). Seeds fixed to 42.

## Pre-trained model disclosure
Fine-tunes `facebook/nllb-200-distilled-600M` on **only the provided dataset**; weights download once and run locally — **no external API calls**. `bert-score` uses `roberta-large` for evaluation only.
