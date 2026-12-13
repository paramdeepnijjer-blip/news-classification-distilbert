# News Article Classification: TextCNN vs. Fine-Tuned DistilBERT

Multi-class text classification of 200K HuffPost articles into 41 categories, comparing a bag-of-embeddings baseline, a custom TextCNN, and two-stage DistilBERT transfer learning.

*Course project for BU DX703 (Advanced Machine Learning & AI), Fall 2026. Python, TensorFlow, PyTorch, Hugging Face.*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-NLP-FFD21E)

[Explore the analysis notebook](DX703_Final_Project_Notebook_%28Part_A%29.ipynb)

## Headline result

Fine-tuning only the last two DistilBERT layers on a 40K-article subset beat every other model on macro-F1, and the held-out test score matched validation.

| Model | Accuracy | Macro-F1 | Weighted F1 | Train time (s) |
|---|---|---|---|---|
| Embedding baseline | 0.5901 | 0.4173 | 0.5618 | 76 |
| TextCNN (V1) | 0.6082 | 0.4800 | 0.5975 | 135 |
| TextCNN + class weights (V2) | 0.5414 | 0.4667 | 0.5545 | 138 |
| DistilBERT, frozen | 0.6024 | 0.4658 | n/a | n/a |
| **DistilBERT, last 2 layers unfrozen** | **0.6469** | **0.5357** | **0.6366** | 504 |

Final test set (20,035 articles, evaluated once): **64.61% accuracy, 0.5356 macro-F1** (validation: 0.5357).

## What I tested and what I learned

- **Class weighting did not help.** I hypothesized balanced weights would lift macro-F1 on rare categories. It lowered both macro-F1 and accuracy, so I rejected it.
- **Frozen pretrained features were not enough.** Frozen DistilBERT fell below the best custom CNN; adapting the top layers gave the biggest gain.
- **Cost vs. gain.** The adapted model took 3.7x the TextCNN training time for +0.056 macro-F1.
- **Overfitting is real.** Validation loss rose while training loss fell, so models were selected on validation macro-F1 with early stopping, not on loss.

## Error analysis

- Weak categories are rare or overlapping: WORLD NEWS (recall 0.22), FIFTY, TASTE.
- Largest confusions are near-synonym labels: HEALTHY LIVING to WELLNESS (32%), PARENTS to PARENTING (36%), TASTE to FOOD & DRINK (51%).
- Training frequency correlates with test F1 (Spearman 0.58): mean F1 is 0.43 for the ten smallest classes and 0.69 for the ten largest.

## Method

- **Data:** HuffPost News Category dataset (Misra, 2018), 2012 to 2018. 200,341 records after cleaning; stratified train/validation/test split of 160,272 / 20,034 / 20,035 (seed 42). Duplicate and conflicting-label checks on normalized text.
- **Custom models:** 20K-token vocabulary, sequences truncated to 64 tokens. TextCNN uses three parallel conv branches (kernel sizes 2, 3, 5; 128 filters each) with global max pooling.
- **Transfer learning:** `distilbert-base-uncased` with a new 41-class head. Stage 1 trains only the head; stage 2 unfreezes the last two transformer layers with separate learning rates (head 1e-4, backbone 2e-5).
- **Hardware:** Google Colab T4 GPU.

## Limitations

- Transfer experiments used one 40K subset and one seed; training budgets across models were not matched.
- Exact-duplicate leakage was checked, near-duplicates were not.
- Results are from 2012 to 2018 HuffPost data and may not carry over to other publishers or recent news.
- With a 35% error rate, any real tagging tool would need human review.

## Reproduce

1. Download the HuffPost dataset (Hugging Face mirror: `khalidalt/HuffPost`).
2. Open [the available notebook](DX703_Final_Project_Notebook_%28Part_A%29.ipynb) in Google Colab with a GPU runtime.
3. Review its installation cells and dataset paths, then execute in order. Only Part A is currently published; full reproduction of all reported experiments is not established.

## Repository contents

- `DX703_Final_Project_Notebook_(Part_A).ipynb` — published analysis notebook.
- `README.md` — experiment summary, results and limitations.
