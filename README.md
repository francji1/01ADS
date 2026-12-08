# Application of Data Science (01ADS)

Materials for the course **01ADS - Application of Data Science** at FJFI CTU in Prague, winter semester 2026/27.
Lecturer: Jiri Franc.

The course combines lectures on applied machine learning, deep learning and large language models
with a semester-long team project.

## Repository structure

- **`lectures/`**
  One folder per lecture, named `LNN_topic/`, added as the semester progresses. Each folder contains
  - `README.md` with the links to all materials of the lecture,
  - the slides as `01ADS_LNN.pdf` (the original lives in Google Slides and is linked from the README) and/or
  - a Jupyter notebook `01ADS_LNN_Topic.ipynb` with an "Open in Colab" badge at its top,
  - optionally `data/`, `pics/` and helper scripts used by the notebook,
  - optionally `supplementary/` with additional material from previous years.

## Lectures 2026/27

| # | Topic | Materials |
|---|---|---|
| 1 | Introduction to 01ADS | [L01_intro](lectures/L01_intro/) |
| 2 | Git & Python environments (uv) | [L02_git_venv](lectures/L02_git_venv/) |
| 3 | Regression on tabular data: workflow, validation, decision trees and ensembles | [L03_decision_trees](lectures/L03_decision_trees/) |
| 4 | Classification: metrics, thresholds, calibration, tabular models; image classification and transfer learning with PyTorch | [L04_classification_nn_tl](lectures/L04_classification_nn_tl/) |
| 5 | Embeddings from images to text: CLIP and zero-shot classification, sentence embeddings, semantic search, multilingual models | [L05_embeddings](lectures/L05_embeddings/) |
| 6 | Word2vec from scratch and an introduction to transformers: tokenisation, attention, encoder vs. decoder, history, benchmarks vs. humans, state of the art | [L06_word2vec_transformers](lectures/L06_word2vec_transformers/) |
| 7 | Contextual and sentence embeddings, semantic search: text generation parameters, pooling and anisotropy, a Quora search benchmark, contrastive fine-tuning live, fine-tuning a Czech encoder for classification; an extended, revised version of the notebook for self-study | [L07_sentence_embeddings](lectures/L07_sentence_embeddings/) |
| 8 | Retrieval-augmented generation (RAG) over FJFI documents: a test set with known answers, from PDF to chunks, BM25/dense/hybrid search, reranking, generation with citations, evaluation, a Gradio chat app | [L08_rag](lectures/L08_rag/) |
| 9 | Time series forecasting on Czech electricity data (load, solar, day-ahead price): an honest day-ahead frame, baselines, regression, ETS/SARIMA(X), tuned CatBoost, the tabular foundation model TabICL, the time series foundation models Chronos and TimesFM (zero-shot and fine-tuned), quantiles, and the switch to 15-minute prices | [L09_time_series](lectures/L09_time_series/) |

## How to run the notebooks

- Open a notebook in Google Colab via the badge at its top (recommended), or
- clone the repository and run it locally:

  ```bash
  git clone https://github.com/francji1/01ADS.git
  ```

  with Python 3.11+ and the packages used by the given notebook (numpy, pandas, scikit-learn,
  matplotlib, seaborn and the libraries of the lecture, e.g. xgboost, lightgbm, catboost, torch,
  transformers, sentence-transformers).

## Course overview

The course covers key topics of applied data science:

1. Data preprocessing and cleaning, exploratory data analysis
2. Project management and working in teams
3. Machine learning basics and advanced techniques
4. Real-world applications of data science

### Learning outcomes

By the end of this course, students will:

- gain a strong understanding of data science workflows and methodologies,
- develop skills in using Python,
- be able to apply data science techniques to solve real-world problems and work in a team.

### Prerequisites

- Basic programming knowledge (Python).
- Familiarity with mathematical and statistical concepts.

Materials from previous years are available in the git history
(last state before the 2026 cleanup: [`3ecb99a`](https://github.com/francji1/01ADS/tree/3ecb99a)).
