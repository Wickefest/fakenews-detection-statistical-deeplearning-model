<div align="center">

# Fake News Detection
## Cross-Domain Generalization with Statistical and Deep Learning Models

<p>
  <img alt="NLP" src="https://img.shields.io/badge/NLP-Text%20Classification-1f6feb?style=for-the-badge">
  <img alt="Models" src="https://img.shields.io/badge/Models-TF--IDF%20%7C%20DistilBERT-6f42c1?style=for-the-badge">
  <img alt="Datasets" src="https://img.shields.io/badge/Datasets-ISOT%20%7C%20LIAR-d73a49?style=for-the-badge">
  <img alt="Author" src="https://img.shields.io/badge/Author-Wickefest-24292f?style=for-the-badge">
</p>

<p>
  <a href="#what-this-report-is-about">Overview</a> ·
  <a href="#headline-results">Results</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#where-to-pick-up-next">Next Steps</a> ·
  <a href="#notebook-map">Notebook Map</a>
</p>

</div>

---

## What this report is about

This project asks a practical question that headline accuracy scores often hide:

> **If a fake-news classifier looks excellent on one dataset, can it still tell truth from falsehood on a different kind of text?**

The study trains two models:

| Family | Model | Representation |
|---|---|---|
| Statistical | Logistic Regression | TF-IDF, up to 50,000 features |
| Deep learning | DistilBERT | Contextual embeddings, fine-tuned for binary classification |

and evaluates them on two public benchmarks that look similar on paper but behave very differently:

| Dataset | Genre | Typical length | Label idea |
|---|---|---|---|
| **ISOT** | Long journalistic articles | ~411 words mean | Source-level real vs fake |
| **LIAR** | Short political claims | ~18 words mean | Claim-level truthfulness |

ISOT real news comes from Reuters. ISOT fake news was scraped from unreliable sites. LIAR claims were rated by PolitiFact. After dropping the ambiguous `half-true` class, LIAR is mapped to binary fake/real.

The report is an ablation study, not a leaderboard chase. It tries to explain **why** transfer fails by isolating:

1. **In-domain fit** — can the models learn ISOT at all?
2. **Dataset artifacts** — do Reuters datelines inflate ISOT scores?
3. **Length mismatch** — does shortening ISOT toward LIAR’s claim length help transfer?
4. **Model family** — does DistilBERT travel better than TF-IDF Logistic Regression?
5. **Target difficulty** — if we train on LIAR itself, is the task simply hard?

The short answer from the notebook: both models can almost perfectly classify ISOT, then fall to roughly the majority-class baseline when tested on LIAR. High single-dataset accuracy is therefore a weak claim about real fake-news understanding.

---

## Headline results

Majority baselines:

| Setting | Accuracy |
|---|---|
| ISOT in-domain | **0.5177** |
| ISOT → LIAR | **0.5566** |
| LIAR in-domain | **0.5568** |

### Logistic Regression (TF-IDF)

| Experiment | Accuracy | Macro F1 | Fake Recall | Real Recall |
|---|---:|---:|---:|---:|
| ISOT raw → ISOT | 0.9872 | 0.99 | 0.99 | 0.99 |
| ISOT clean → ISOT | 0.9802 | 0.98 | 0.98 | 0.98 |
| ISOT short → ISOT | 0.9542 | 0.95 | 0.93 | 0.98 |
| ISOT raw → LIAR | 0.5574 | 0.41 | 0.95 | 0.07 |
| ISOT clean → LIAR | 0.5544 | 0.45 | 0.89 | 0.14 |
| ISOT short → LIAR | 0.5515 | 0.45 | 0.88 | 0.14 |
| LIAR → LIAR | 0.6316 | 0.62 | 0.74 | 0.50 |

### DistilBERT

| Experiment | Accuracy | Macro F1 | Fake Recall | Real Recall |
|---|---:|---:|---:|---:|
| ISOT raw → ISOT | 0.9998 | 1.00 | 1.00 | 1.00 |
| ISOT clean → ISOT | 0.9982 | 1.00 | 1.00 | 1.00 |
| ISOT short → ISOT | 0.9919 | 0.99 | 1.00 | 0.98 |
| ISOT raw → LIAR | 0.5568 | 0.36 | 1.00 | 0.00 |
| ISOT clean → LIAR | 0.5680 | 0.49 | 0.87 | 0.19 |
| ISOT short → LIAR | 0.5319 | 0.50 | 0.72 | 0.30 |
| LIAR → LIAR | 0.6419 | 0.64 | 0.63 | 0.66 |

**What to take from the table**

- In-domain ISOT scores are near perfect, especially for DistilBERT.
- Cross-domain ISOT → LIAR scores collapse to the LIAR majority baseline.
- Removing Reuters cues barely moves Logistic Regression across domains. DistilBERT recovers a little, then still fails.
- Shortening ISOT does not rescue transfer, so length is not the main problem.
- Training on LIAR does beat the LIAR baseline, so the target task is hard but not impossible.

---

## Experimental design

```mermaid
flowchart LR
    A[ISOT articles] --> B[Clean / artifact / length variants]
    C[LIAR claims] --> D[Binary labels]
    B --> E[TF-IDF + Logistic Regression]
    B --> F[DistilBERT fine-tune]
    D --> E
    D --> F
    E --> G[In-domain tests]
    F --> G
    E --> H[Cross-domain ISOT to LIAR]
    F --> H
    G --> I[Compare against majority baseline]
    H --> I
```

Seven shared experiments are run for each model:

| # | Train | Test | Purpose |
|---|---|---|---|
| 1 | ISOT raw | ISOT | Functional in-domain baseline |
| 2 | ISOT without Reuters datelines | ISOT | Artifact check inside ISOT |
| 3 | ISOT shortened to 50 words | ISOT | Length check inside ISOT |
| 4 | ISOT raw | LIAR | Main cross-domain test |
| 5 | ISOT cleaned | LIAR | Does artifact removal help transfer? |
| 6 | ISOT short | LIAR | Does length matching help transfer? |
| 7 | LIAR | LIAR | Is LIAR learnable in-domain? |

All splits use **random seed 42** and stratified sampling. Metrics are accuracy, precision, recall, F1, and confusion matrices, always compared with a majority-class dummy classifier.

---

## Repository layout

```text
.
├── nlp_fake_news.ipynb     # Full report, code, figures, and discussion
├── README.md               # This guide
├── requirements.txt        # Python dependencies
├── data/
│   ├── ISOT/
│   │   ├── Fake.csv
│   │   └── True.csv
│   └── liar/
│       ├── train.tsv
│       ├── valid.tsv
│       ├── test.tsv
│       └── README
└── .gitattributes          # Git LFS tracking for large ISOT files
```

The notebook is the report. Start there if you want the writing, plots, and experiment-by-experiment commentary.

---

## Quick start

### 1. Clone

```bash
git lfs install
git clone https://github.com/Wickefest/fakenews-detection-statistical-deeplearning-model.git
cd fakenews-detection-statistical-deeplearning-model
git lfs pull
```

ISOT CSVs are stored with Git LFS because they are larger than GitHub’s recommended file size.

### 2. Install

Python 3.10+ is recommended. A GPU helps DistilBERT, but the statistical pipeline can run on CPU.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 3. Open the notebook

```bash
jupyter notebook nlp_fake_news.ipynb
```

Run cells from top to bottom. DistilBERT fine-tuning is the slow part; expect several training runs across the seven experimental conditions.

---

## Data notes

**ISOT**  
Source: [University of Victoria ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)  
Files: `Fake.csv`, `True.csv` with `title`, `text`, `subject`, `date`.  
The notebook labels fake as `0` and real as `1`, drops duplicates and empty texts, and strips URLs.

Known shortcut: about **80%** of real ISOT articles begin with a Reuters dateline such as `WASHINGTON (Reuters) -`.

**LIAR**  
Source: [Hugging Face `ucsbnlp/liar`](https://huggingface.co/datasets/ucsbnlp/liar)  
Original paper: Wang (2017).  
The three official splits are concatenated because cross-domain testing uses the full binary set.

Label mapping:

| Original LIAR label | Binary label |
|---|---|
| pants-fire, false, barely-true | Fake (`0`) |
| mostly-true, true | Real (`1`) |
| half-true | dropped |

Please respect the original dataset licenses. LIAR is provided for research use.

---

## Notebook map

| Section | What you will find |
|---|---|
| 1. Introduction | Problem, research questions, datasets, evaluation protocol |
| 2. Implementation | Loading, cleaning, EDA, TF-IDF Logistic Regression, DistilBERT |
| Results | Baseline, Logistic Regression, and DistilBERT comparison tables |
| 3. Conclusion | Cross-domain failure analysis and project reflections |
| References | Ahmed et al., Wang, Sanh et al., Vosoughi et al., and related work |

---

## Where to pick up next

If you are opening this repository for the first time, use this order:

1. **Read the introduction in the notebook** to see the research questions and why ISOT versus LIAR is the interesting boundary.
2. **Skim the results tables** in section *Results*. The collapse from ~0.99 ISOT accuracy to ~0.56 LIAR accuracy is the main finding.
3. **Re-run the notebook** if you want to reproduce the numbers. Confirm that `data/ISOT/` and `data/liar/` are present after `git lfs pull`.
4. **Inspect the cross-domain recall scores**, especially real-class recall. Accuracy alone is misleading because the models often default toward the fake class.

If you want to extend the work, the most useful next experiments are:

- **Error analysis** on LIAR claims that ISOT-trained models miss.
- **Feature / attention inspection** to see whether models still lean on source style after dateline removal.
- **A third corpus** such as FakeNewsNet or WELFake, to test whether the same transfer failure appears outside the ISOT–LIAR pair.
- **Richer LIAR features** such as speaker or party, which this study deliberately left unused in order to keep the comparison text-only.
- **Calibration and abstention**, because a deployed detector should be allowed to say “unsure” rather than force a binary call.

The notebook itself already names the remaining gap: the study shows *that* transfer fails, but not yet *which linguistic or semantic signals* the models actually used.

---

## Reproducibility checklist

- [x] Fixed random seed `42`
- [x] Stratified train/test splits
- [x] Shared metrics across both model families
- [x] Majority-class baselines for every evaluation setting
- [x] Ablations for Reuters artifacts and article length
- [ ] Saved model checkpoints
- [ ] Automated test / CI run of the statistical pipeline

---

## Citation

If you use this report, please also cite the original datasets and DistilBERT:

```bibtex
@inproceedings{ahmed2017isot,
  title={Detection of Online Fake News Using N-Gram Analysis and Machine Learning Techniques},
  author={Ahmed, Hadeer and Traore, Issa and Saad, Sherif},
  year={2017}
}

@inproceedings{wang2017liar,
  title={"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection},
  author={Wang, William Yang},
  year={2017}
}

@article{sanh2019distilbert,
  title={DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter},
  author={Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  year={2019}
}
```

---

## Author

**Wickefest**  
Repository: [`fakenews-detection-statistical-deeplearning-model`](https://github.com/Wickefest/fakenews-detection-statistical-deeplearning-model)

<div align="center">

*High in-domain accuracy is a starting point. Cross-dataset testing is the real evaluation.*

</div>
