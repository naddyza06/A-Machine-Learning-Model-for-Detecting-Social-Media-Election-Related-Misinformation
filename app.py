"""Streamlit interface for the isiZulu election misinformation classifier.

Put this file in the project folder, next to model.py, then run (PowerShell):

    .\\.venv\\Scripts\\python.exe -m pip install -r requirements-app.txt
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py

The app runs on this computer only. Text that is typed or uploaded stays in
memory for the session; it is not saved or sent anywhere unless you press a
download button. Every prediction is a research output that a person must
verify against dated evidence before it is used.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# model.py must be imported before best_model.joblib is loaded: the saved pipeline
# contains model.TextCleaner, and joblib looks that class up by its module name.
import model as research  # noqa: E402

DEFAULT_RUN = "runs/honours_v2"
LABEL_NAMES = {"misinformation": "Misinformation", "non_misinformation": "Not misinformation"}
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "multinomial_nb": "Multinomial Naive Bayes",
    "afroxlmr": "AfroXLMR",
}
MIN_CHARS = 5  # same rule as model.py: text must be longer than 5 characters after cleaning


# --------------------------------------------------------------------------- helpers
def resolve(path_text: str) -> Path:
    """Paths typed in the sidebar are read relative to the project folder."""
    p = Path(path_text.strip().strip('"'))
    return p if p.is_absolute() else HERE / p


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path: Path) -> dict | None:
    """Returns None when the file does not exist, so missing records never crash the app."""
    if not path.is_file():
        return None
    try:
        return _read_json(str(path), path.stat().st_mtime)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def file_sha256(path: str, mtime: float) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid(text: str) -> bool:
    return len(research.clean(text)) > MIN_CHARS


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


# --------------------------------------------------------------------------- classical model
@st.cache_resource(show_spinner="Loading the model…")
def load_classical(path: str, mtime: float):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe = joblib.load(path)
    # keep version warnings from scikit-learn; ignore library deprecation notices
    notes = sorted({str(w.message).splitlines()[0] for w in caught if issubclass(w.category, UserWarning)})
    return pipe, notes


def classical_predict(pipe, texts: list[str]) -> pd.DataFrame:
    out = pd.DataFrame({"predicted_label": pipe.predict(texts)})
    if hasattr(pipe, "predict_proba"):  # Random Forest, Logistic Regression, Naive Bayes
        proba = pipe.predict_proba(texts)
        classes = list(pipe.classes_)
        for lab in research.LABELS:
            out[f"score_{lab}"] = proba[:, classes.index(lab)] if lab in classes else 0.0
        out["model_score"] = proba.max(axis=1)
    else:  # Linear SVM gives no score on a 0-1 scale
        for lab in research.LABELS:
            out[f"score_{lab}"] = np.nan
        out["model_score"] = np.nan
    return out


# --------------------------------------------------------------------------- AfroXLMR (optional)
def afroxlmr_libraries() -> bool:
    """True when PyTorch and transformers are installed (they are not needed for the classical model)."""
    for name in ("torch", "transformers"):
        try:
            if importlib.util.find_spec(name) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


@st.cache_resource(show_spinner="Loading AfroXLMR. This can take a minute the first time…")
def load_afroxlmr(checkpoint: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint)
    net = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    net.eval()
    return tok, net


def afroxlmr_predict(tok, net, texts: list[str], max_len: int = 128, batch_size: int = 16) -> pd.DataFrame:
    import torch
    from train_afroxlmr import light_clean  # same text handling as in training

    id2label = {int(k): v for k, v in net.config.id2label.items()}
    parts = []
    for start in range(0, len(texts), batch_size):
        chunk = [light_clean(t) for t in texts[start:start + batch_size]]
        enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        with torch.inference_mode():
            parts.append(torch.softmax(net(**enc).logits, dim=-1).cpu().numpy())
    proba = np.vstack(parts)
    order = [id2label[i] for i in range(proba.shape[1])]
    out = pd.DataFrame({"predicted_label": [order[i] for i in proba.argmax(axis=1)]})
    for lab in research.LABELS:
        out[f"score_{lab}"] = proba[:, order.index(lab)] if lab in order else 0.0
    out["model_score"] = proba.max(axis=1)
    return out


# --------------------------------------------------------------------------- page
st.set_page_config(page_title="isiZulu Misinformation Checker", page_icon=":material/fact_check:", layout="wide")
st.session_state.setdefault("history", [])

st.title("isiZulu election misinformation checker")
st.caption(
    "Research prototype from the BICT Honours study *A Machine Learning Model for Detecting Social Media "
    "Election-Related Misinformation in Low-Resource Languages: A Case of isiZulu* (University of Mpumalanga)."
)
st.info(
    "This tool supports fact-checkers; it does not decide what is true. Treat every result as a lead to check "
    "against dated evidence, such as fact-checks, Real411 decisions, or official statements.",
    icon=":material/info:",
)

# --------------------------------------------------------------------------- sidebar: model choice and record
with st.sidebar:
    st.header("Model")
    run_dir = resolve(st.text_input("Run folder", DEFAULT_RUN, help="The folder that model.py created, e.g. runs/honours_v2"))
    clf_path = run_dir / "models" / "best_model.joblib"
    clf_sel = read_json(run_dir / "models" / "selection.json") or {}
    afx_dir = run_dir / "afroxlmr"
    afx_ckpt = afx_dir / "checkpoint"
    afx_sel = read_json(afx_dir / "selection.json") or {}
    afx_found = (afx_ckpt / "config.json").is_file()
    afx_libs = afroxlmr_libraries()

    options = (["classical"] if clf_path.is_file() else []) + (["afroxlmr"] if afx_found and afx_libs else [])
    if not options:
        st.error(f"No saved model was found in `{run_dir}`. Check the run folder.")
        st.stop()
    winner = clf_sel.get("winner", "classical")
    choice = st.radio(
        "Classifier",
        options,
        format_func=lambda o: f"{MODEL_NAMES.get(winner, 'Classical model')} (selected model)" if o == "classical" else "AfroXLMR (transformer)",
    )
    if not afx_found:
        st.caption("AfroXLMR is off: copy the `afroxlmr` folder (with `checkpoint`) from Google Drive into the run folder to add it.")
    elif not afx_libs:
        st.caption("AfroXLMR checkpoint found. To use it, install `torch`, `transformers` and `sentencepiece`.")

    st.divider()
    st.subheader("Model record")
    trusted = True
    if choice == "classical":
        st.markdown(f"**Algorithm:** {MODEL_NAMES.get(winner, winner)}")
        st.markdown("**Features:** word 1–2-grams and character 3–5-grams (TF-IDF)")
        if clf_sel:
            st.markdown(f"**Chosen by:** {clf_sel.get('selection_rule', 'n/a')}")
            st.markdown(f"**Fitted on:** {clf_sel.get('fit_partition', 'n/a')}")
            ok = file_sha256(str(clf_path), clf_path.stat().st_mtime) == clf_sel.get("model_sha256")
            if ok:
                st.success("Model file matches the SHA-256 fingerprint recorded when it was selected.", icon=":material/verified:")
            else:
                st.error("The model file has changed since it was selected.", icon=":material/gpp_bad:")
                trusted = st.checkbox("Load it anyway (only if you created this file yourself)")
            saved = clf_sel.get("versions", {})
            installed = {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
            diff = [f"{k} {saved[k]} (saved) vs {installed[k]} (installed)" for k in installed if k in saved and saved[k] != installed[k]]
            if diff:
                st.warning("Package versions differ from the ones used to save the model:\n\n- " + "\n- ".join(diff)
                           + "\n\nInstall the versions in requirements.txt so the predictions match.")
        else:
            st.warning("selection.json is missing, so the model file cannot be checked.")
            trusted = st.checkbox("Load the model anyway (only if you created this file yourself)")
        metrics = read_json(run_dir / "evaluation" / "test_metrics.json")
        manifest = read_json(run_dir / "evaluation" / "evaluation_manifest.json") or {}
    else:
        st.markdown(f"**Base model:** {afx_sel.get('base_model', 'Davlan/afro-xlmr-base')}")
        if "best_epoch" in afx_sel:
            st.markdown(f"**Best epoch:** {afx_sel['best_epoch']} (chosen on validation macro-F1)")
        metrics = read_json(run_dir / "afroxlmr_evaluation" / "test_metrics.json")
        manifest = read_json(run_dir / "afroxlmr_evaluation" / "evaluation_manifest.json") or {}

    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Test macro-F1", f"{metrics['macro_f1']:.2f}")
        c2.metric("Test accuracy", f"{metrics['accuracy']:.2f}")
        n_test = manifest.get("test_rows")
        st.caption(f"Measured once on the sealed test set{f' of {n_test} posts' if n_test else ''}. "
                   "A test set this small cannot show how well the model works.")

if not trusted:
    st.warning("Prediction is switched off until the model file is checked.")
    st.stop()

# Build the prediction function for the chosen model.
if choice == "classical":
    pipe, load_notes = load_classical(str(clf_path), clf_path.stat().st_mtime)
    for note in load_notes:
        st.sidebar.warning(note)
    predict = lambda texts: classical_predict(pipe, texts)  # noqa: E731
    reads = research.clean
    n_trees = clf_sel.get("classifier_parameters", {}).get("n_estimators")
    score_help = (f"Share of the {n_trees} decision trees that voted for each label." if winner == "random_forest" and n_trees
                  else "The model's own score for each label.") + " It is not a calibrated probability."
else:
    tok, net = load_afroxlmr(str(afx_ckpt))
    max_len = afx_sel.get("hyperparameters", {}).get("max_length", 128)
    predict = lambda texts: afroxlmr_predict(tok, net, texts, max_len)  # noqa: E731
    from train_afroxlmr import light_clean as reads
    score_help = "Softmax output of the transformer. It is not a calibrated probability."
model_label = MODEL_NAMES.get(winner if choice == "classical" else "afroxlmr", choice)


def show_result(text: str, row: pd.Series) -> None:
    label = row["predicted_label"]
    with st.container(border=True):
        if label == "misinformation":
            st.markdown("### :orange[:material/flag:] Flagged as possible misinformation")
        else:
            st.markdown("### :blue[:material/outlined_flag:] Not flagged as misinformation")
        st.badge("Needs human verification", icon=":material/person_search:", color="orange" if label == "misinformation" else "gray")
        if not np.isnan(row["model_score"]):
            for lab in research.LABELS:
                st.progress(float(row[f"score_{lab}"]), text=f"{LABEL_NAMES[lab]}: {pct(row[f'score_{lab}'])}")
            st.caption(score_help + " With so little training data, a high score is not a sign of certainty.")
        with st.expander("What the model read"):
            st.code(reads(text), language=None, wrap_lines=True)
            st.caption("Links, @mentions and the # symbol are removed before the model sees the text"
                       + (" and the text is lower-cased." if choice == "classical" else "."))
        st.markdown("**Next step:** check the claim against dated evidence before acting on this result. "
                    "*Not flagged* does not mean the post is true.")


tab_one, tab_file, tab_about = st.tabs(["Check a post", "Check a CSV file", "About the model"])

# --------------------------------------------------------------------------- tab 1: one post
with tab_one:
    text = st.text_area("Post or comment", height=150, placeholder="Paste an isiZulu or isiZulu–English comment here…")
    if st.button("Check post", type="primary", icon=":material/search:"):
        if not is_valid(text):
            st.error("The text is empty or too short once links, @mentions and # are removed. Paste a longer comment.")
        else:
            row = predict([text]).iloc[0]
            st.session_state.last = (text, row, choice)
            st.session_state.history.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_label,
                "text": text,
                "predicted_label": row["predicted_label"],
                "model_score": None if np.isnan(row["model_score"]) else round(float(row["model_score"]), 3),
                "status": "human_verification_required",
            })
    last = st.session_state.get("last")
    if last and last[2] == choice:
        show_result(last[0], last[1])

    if st.session_state.history:
        st.subheader("Checked in this session")
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, hide_index=True, column_config={"text": st.column_config.TextColumn("text", width="large")})
        c1, c2 = st.columns([1, 1])
        c1.download_button("Download session log (CSV)", hist.to_csv(index=False).encode("utf-8-sig"),
                           file_name="session_predictions.csv", mime="text/csv", icon=":material/download:")
        if c2.button("Clear session log", icon=":material/delete:"):
            st.session_state.history = []
            st.session_state.pop("last", None)
            st.rerun()

# --------------------------------------------------------------------------- tab 2: CSV file
with tab_file:
    st.markdown("Upload a CSV file with one post per row. The file is read in memory and is not saved. "
                "Other columns are kept, and three are added: `predicted_label`, `model_score` and `status`.")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        raw = upload.getvalue()
        df = None
        for enc in ("utf-8-sig", "cp1252"):  # Excel on Windows often saves CSV files as cp1252
            try:
                df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding=enc)
                break
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                continue
        if df is None or df.empty:
            st.error("The file could not be read as a CSV file with at least one row.")
        else:
            cols = list(df.columns)
            col = st.selectbox("Column with the post text", cols, index=cols.index("text") if "text" in cols else 0)
            st.caption(f"{len(df):,} rows found.")
            if st.button("Run predictions", type="primary", icon=":material/play_arrow:"):
                texts = df[col].astype(str).tolist()
                valid = np.array([is_valid(t) for t in texts])
                out = df.copy()
                out["predicted_label"] = ""
                out["model_score"] = np.nan
                if valid.any():
                    with st.spinner(f"Checking {int(valid.sum()):,} posts…"):
                        res = predict([t for t, v in zip(texts, valid) if v])
                    out.loc[valid, "predicted_label"] = res["predicted_label"].to_numpy()
                    out.loc[valid, "model_score"] = res["model_score"].round(3).to_numpy()
                out["status"] = np.where(valid, "human_verification_required", "invalid_short_text")
                st.session_state.batch = (upload.name, len(raw), choice, out)
            batch = st.session_state.get("batch")
            if batch and batch[:3] == (upload.name, len(raw), choice):
                out = batch[3]
                counts = out["predicted_label"].value_counts()
                c1, c2, c3 = st.columns(3)
                c1.metric("Flagged as possible misinformation", int(counts.get("misinformation", 0)))
                c2.metric("Not flagged", int(counts.get("non_misinformation", 0)))
                c3.metric("Too short to check", int((out["status"] == "invalid_short_text").sum()))
                st.dataframe(out, hide_index=True)
                st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{Path(upload.name).stem}_predictions.csv", mime="text/csv",
                                   icon=":material/download:")

# --------------------------------------------------------------------------- tab 3: about
with tab_about:
    prep = read_json(run_dir / "prepared" / "preparation_summary.json") or {}
    splits = (read_json(run_dir / "splits" / "split_summary.json") or {}).get("actual", {})
    st.subheader("How a post is checked")
    if choice == "classical":
        if winner == "random_forest" and n_trees:
            decision = (f"Each of the {n_trees} decision trees in the Random Forest votes for a label, "
                        "and the label with the most votes is the result.")
        else:
            decision = (f"The {MODEL_NAMES.get(winner, winner)} compares these features with the patterns it learned "
                        "from the labelled training posts and returns one of two labels.")
        st.markdown(
            "1. **Cleaning.** Links, @mentions and the # symbol are removed, and the text is lower-cased.\n"
            "2. **Features.** The text is turned into weighted counts (TF-IDF) of single words, word pairs and short "
            "letter sequences. Letter sequences suit isiZulu, where words are built by joining prefixes and suffixes "
            "to a root, so related words share parts.\n"
            f"3. **Decision.** {decision}\n"
            "4. **Verification.** A person checks the claim against dated evidence. The model never makes the final call."
        )
    else:
        st.markdown(
            "1. **Cleaning.** Links, @mentions and the # symbol are removed (capital letters are kept).\n"
            "2. **Reading.** AfroXLMR, a multilingual transformer adapted to 17 African languages, including "
            "isiZulu, reads the text as sub-word tokens.\n"
            "3. **Decision.** The fine-tuned classification layer returns one of two labels.\n"
            "4. **Verification.** A person checks the claim against dated evidence. The model never makes the final call."
        )
    st.subheader("What it was trained on")
    if prep:
        cc = prep.get("class_counts", {})
        line = (f"{prep.get('retained_rows', '?')} verified posts ({cc.get('misinformation', '?')} misinformation and "
                f"{cc.get('non_misinformation', '?')} non-misinformation) about {prep.get('group_count', '?')} claims")
        if "train" in splits:
            line += f"; the model learned from the {splits['train']['rows']} training posts only"
        st.markdown(line + ".")
    else:
        st.markdown("The data summary for this run was not found.")
    st.subheader("Limits")
    st.markdown(
        "- The dataset is very small, so results on new posts are not reliable.\n"
        "- The model looks for patterns in wording. It does not check facts, read links, or judge intent.\n"
        "- It was trained on public YouTube comments about the 2024 South African elections. Other topics, "
        "platforms, or languages are out of scope.\n"
        "- Use it as a research demonstration, never to remove posts or take action against anyone."
    )
    st.caption("AN Manthenga · BICT Honours · University of Mpumalanga · Model record files: "
               f"`{run_dir.relative_to(HERE) if run_dir.is_relative_to(HERE) else run_dir}`")
