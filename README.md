# Machine Unlearning for NLP Text Classification

An empirical exploration of **class-level machine unlearning** on a fine-tuned **DistilBERT** model using the **AG News** topic classification dataset, comparing **Gradient Ascent with Few-Shot Relearning** against **Label Randomization (Shuffled Finetuning)**.

📄 **Full Course Report:** [`Report`](/report.pdf)

---

## Overview

Retraining a model from scratch whenever data must be removed becomes costly as datasets grow or removal requests occur repeatedly. This project investigates two lightweight alternatives for removing a target class (**Sports** as the forget class; **World**, **Business**, and **Sci/Tech** as retain classes) from a text classifier:

1. **Gradient Ascent + Few-Shot Relearning (Model-Level):** Maximizes cross-entropy loss on the forget class to push performance down, then uses a small retain subset (50 samples per retain class = 150 samples, ~2% of the retain split) to recover retain-class accuracy.
2. **Label Randomization / Shuffled Finetuning (Data-Level):** Relabels forget-class samples randomly across the retain classes and fine-tunes so the model no longer recognizes the target class.

---

## Key Takeaways & Results

Evaluating class unlearning balances two goals: driving **forget-class accuracy** near `0%` while keeping **retain-class accuracy** close to the original model.

| Method / Setup | Retain Avg. Acc. | Forget Acc. (`Sports`) | Notes |
| :--- | :---: | :---: | :--- |
| **Original Fine-Tuned DistilBERT** | 93% | 99% | Baseline (96% World, 91% Business, 93% Sci/Tech) |
| **Gradient Ascent (`lr=5e-5`)** | — | 0% | Catastrophic collapse; degenerates toward predicting `World` |
| **Gradient Ascent (`lr=1e-6`) + Few-Shot (`lr=5e-5`, 50/class)** | 93% | 0% | Recovers retain performance using ~2% retain data |
| **Label Randomization (`lr=5e-5`, 5 epochs)** | 84% | 1% | Avoids a second relearning stage, with lower retain accuracy |

*(See [`Report`](/report.pdf) for full per-class tables, hyperparameter ablations, and figures.)*

---

## Repository Structure

```text
├── README.md
├── report.pdf              # Full project report          
├── requirements.txt
└── src/
    ├── config.py             # Seed, device, model name, hyperparameters
    ├── data.py               # AGNewsDataset, load_ag_news_data, forget/retain & few-shot splits
    ├── unlearning.py         # Gradient ascent, GA+KL, random reinit, label randomization, few-shot relearning
    ├── evaluate.py           # Overall/per-class evaluation + membership inference attack
    ├── visualize.py          # Plotting helpers (class bars, few-shot ablation, confusion matrices, MIA)
    └── run_experiments.py    # End-to-end experiment pipeline & summary printout
