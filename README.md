# isiZulu election misinformation: research code

Code for the BICT Honours minor dissertation *A Machine Learning Model for Detecting Social Media Election-Related Misinformation in Low-Resource Languages: A Case of isiZulu* (AN Manthenga, University of Mpumalanga, 2026).

The pipeline collects public YouTube comments with the YouTube Data API v3, supports screening and independent double annotation against published fact-checks, exports a verified dataset, and splits it so that posts about the same claim never appear in both training and test data. It then trains and compares four classical models, fine-tunes AfroXLMR in Google Colab, evaluates once on a sealed test set, and labels new text through a command or a local web interface. Every prediction is marked for human verification.

## What is in this repository

| File | Purpose |
|---|---|
| `real411_leads.py` | Filters the Real411 archive to the study window and builds a leads worksheet |
| `collect_youtube.py` | Searches for videos per query and collects comments and replies within the date window |
| `dataset_builder.py` | Combines batches, removes duplicates, pairs annotations, exports and fingerprints the dataset |
| `extract_comments.py` | Separates comments and replies (the modelling unit) from video records |
| `start_v2.py` | Creates the screening log and the empty evidence log |
| `make_annotation_files.py` | Creates two independent annotation files |
| `annotation_agreement.py` | Calculates raw agreement and Cohen's kappa and lists disagreements |
| `model.py` | Prepares and splits the data, trains and selects a model, evaluates it once, and predicts |
| `cv_compare.py` | Grouped, stratified five-fold cross-validation on the development data |
| `train_afroxlmr.py`, `AfroXLMR_Colab.ipynb` | Fine-tune and evaluate AfroXLMR in Google Colab |
| `app.py`, `.streamlit/config.toml` | Local Streamlit web interface |
| `collect_x.py` | Optional X (Twitter) collector; not used in the study, as X access is paid |
| `COMMANDS_v2.txt` | The command sequence used in the study |
| `data/` | Search queries, election keywords and empty templates only |
| `make_practice_data.py` | Creates an artificial practice dataset (random pseudo-words) used by the tests |
| `tests/` | 25 automated tests that run on synthetic data |

## What is not included, and why

The collected comments, annotation files, evidence log, data splits and trained models are not in this repository. The comments contain personal information protected by the Protection of Personal Information Act, and the study's ethical clearance (protocol UMP/Manthenga222234989/BICTHons/2026/08) requires research data to be kept in restricted storage. The YouTube API key is also excluded. The code can be read and its tests run, but the full pipeline cannot be rerun without collecting and labelling new data.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To collect data, copy `.env.example` to `.env` and add your own YouTube Data API key. Never commit `.env`.

## Web interface

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The interface needs a trained model in `runs/honours_v2` and opens at http://localhost:8501.

## Responsible use

This is a research prototype trained on 16 labelled posts. It is not ready for real-world deployment, and every label it gives must be checked by a person against published evidence.
