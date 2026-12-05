"""Streamlit dashboard for IMDb Review Sentiment Mining.

Loads pre-fitted vectorizers, tokenizers, classical ML models, Keras LSTM /
LSTM+CNN models, LDA topic model, and evaluation metrics from artifacts/.
Never trains inside the dashboard.
"""

import json
import os
import pickle

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("KERAS_HOME", "/tmp/keras_home")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from wordcloud import WordCloud

from imdb_extract import fetch_reviews_from_url, parse_html
from text_utils import (
    MAX_SEQUENCE_LEN,
    overall_score_band,
    preprocess_text,
    review_sentiment_description,
)

ARTIFACTS_DIR = "artifacts"

MODEL_COLUMNS = {
    "Multinomial Naive Bayes": "prob_nb",
    "Logistic Regression": "prob_lr",
    "Word2Vec + LSTM": "prob_lstm",
    "Word2Vec + LSTM+CNN": "prob_lstm_cnn",
}


def ensure_nltk_resources() -> None:
    """Download lightweight NLTK corpora if missing on the machine."""
    for pkg, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@st.cache_resource
def load_artifacts() -> dict:
    """Load all saved preprocessing objects, models, and metrics from disk."""
    ensure_nltk_resources()

    with open(os.path.join(ARTIFACTS_DIR, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "count_vectorizer.pkl"), "rb") as f:
        count_vec = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
        tfidf_vec = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "keras_tokenizer.pkl"), "rb") as f:
        keras_tok = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "nb_model.pkl"), "rb") as f:
        nb_model = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "lr_model.pkl"), "rb") as f:
        lr_model = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "lda_vectorizer.pkl"), "rb") as f:
        lda_vec = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "lda_model.pkl"), "rb") as f:
        lda_model = pickle.load(f)

    lstm_model = load_model(os.path.join(ARTIFACTS_DIR, "lstm_model.keras"))
    lstm_cnn_model = load_model(os.path.join(ARTIFACTS_DIR, "lstm_cnn_model.keras"))
    metrics_df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "metrics.csv"))

    return {
        "config": config,
        "count_vec": count_vec,
        "tfidf_vec": tfidf_vec,
        "keras_tok": keras_tok,
        "nb_model": nb_model,
        "lr_model": lr_model,
        "lstm_model": lstm_model,
        "lstm_cnn_model": lstm_cnn_model,
        "lda_vec": lda_vec,
        "lda_model": lda_model,
        "metrics_df": metrics_df,
    }


def score_dataframe(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Clean review texts and compute P(positive) for all four saved models."""
    scored = df.copy()
    scored["text"] = scored["text"].fillna("").astype(str)
    scored = scored[scored["text"].str.strip().ne("")].reset_index(drop=True)

    scored["clean_text"] = [preprocess_text(t) for t in scored["text"]]
    texts = scored["clean_text"].tolist()

    X_bow = art["count_vec"].transform(texts)
    X_tfidf = art["tfidf_vec"].transform(texts)
    maxlen = int(art["config"].get("maxlen", MAX_SEQUENCE_LEN))
    seqs = art["keras_tok"].texts_to_sequences(texts)
    X_seq = pad_sequences(seqs, maxlen=maxlen, padding="pre", truncating="pre")

    scored["prob_nb"] = art["nb_model"].predict_proba(X_bow)[:, 1]
    scored["prob_lr"] = art["lr_model"].predict_proba(X_tfidf)[:, 1]
    scored["prob_lstm"] = art["lstm_model"].predict(X_seq, verbose=0).ravel()
    scored["prob_lstm_cnn"] = art["lstm_cnn_model"].predict(X_seq, verbose=0).ravel()
    return scored


@st.cache_data(show_spinner="Scoring reviews...")
def load_and_score_source(
    source_kind: str,
    file_bytes: bytes | None,
    file_name: str,
    max_reviews: int | None = 500,
) -> tuple[pd.DataFrame, int]:
    """Load default pre-scored dataset or parse and score an uploaded HTML/CSV."""
    art = load_artifacts()

    if source_kind == "default":
        scored_path = os.path.join(ARTIFACTS_DIR, "reviews_scored.csv")
        if os.path.exists(scored_path):
            full_df = pd.read_csv(scored_path)
            total_n = len(full_df)
            if max_reviews is not None:
                return full_df.head(max_reviews).reset_index(drop=True), total_n
            return full_df, total_n
        raw_df = pd.read_csv("reviews.csv")
        total_n = len(raw_df)
        if max_reviews is not None:
            raw_df = raw_df.head(max_reviews).reset_index(drop=True)
        return score_dataframe(raw_df, art), total_n

    if source_kind == "html":
        html_str = file_bytes.decode("utf-8", errors="ignore")
        raw_df = parse_html(html_str)
    else:
        from io import BytesIO

        raw_df = pd.read_csv(BytesIO(file_bytes))

    if "text" not in raw_df.columns:
        raise ValueError(
            f"Uploaded file '{file_name}' must contain a 'text' column."
        )
    total_n = len(raw_df)
    if max_reviews is not None:
        raw_df = raw_df.head(max_reviews).reset_index(drop=True)
    return score_dataframe(raw_df, art), total_n


@st.cache_data(show_spinner="Fetching reviews from IMDb and scoring...")
def load_and_score_url(url: str, max_reviews: int | None = 200) -> tuple[pd.DataFrame, int]:
    """Fetch reviews directly from an IMDb URL and score them."""
    art = load_artifacts()
    raw_df = fetch_reviews_from_url(url, max_reviews=max_reviews)
    total_n = len(raw_df)
    return score_dataframe(raw_df, art), total_n


@st.cache_data
def get_top_ngrams(
    clean_texts: tuple[str, ...], ngram_range: tuple[int, int], top_n: int = 15
) -> pd.DataFrame:
    """Compute top unigrams or bigrams from cleaned review text."""
    non_empty = [t for t in clean_texts if t and t.strip()]
    if not non_empty:
        return pd.DataFrame(columns=["term", "count"])
    vec = CountVectorizer(ngram_range=ngram_range, max_features=3000)
    mat = vec.fit_transform(non_empty)
    counts = np.asarray(mat.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(counts)[::-1][:top_n]
    return pd.DataFrame({"term": terms[order], "count": counts[order]})


@st.cache_data
def build_wordcloud_array(clean_texts: tuple[str, ...]) -> np.ndarray | None:
    """Generate a cached word cloud image array for the active corpus."""
    corpus_blob = " ".join(t for t in clean_texts if t)
    if not corpus_blob.strip():
        return None
    wc = WordCloud(
        width=600,
        height=420,
        background_color="white",
        max_words=120,
        random_state=42,
    ).generate(corpus_blob)
    return wc.to_array()


@st.cache_data
def compute_tfidf_matrix(clean_texts: tuple[str, ...]):
    """Transform cleaned review texts with the saved TF-IDF vectorizer."""
    art = load_artifacts()
    return art["tfidf_vec"].transform(list(clean_texts))


def predict_single_review(raw_text: str, art: dict) -> dict:
    """Score one review across all models and extract LR word contributions."""
    clean = preprocess_text(raw_text)
    X_bow = art["count_vec"].transform([clean])
    X_tfidf = art["tfidf_vec"].transform([clean])
    maxlen = int(art["config"].get("maxlen", MAX_SEQUENCE_LEN))
    seq = art["keras_tok"].texts_to_sequences([clean])
    X_seq = pad_sequences(seq, maxlen=maxlen, padding="pre", truncating="pre")

    probs = {
        "Multinomial Naive Bayes": float(art["nb_model"].predict_proba(X_bow)[0, 1]),
        "Logistic Regression": float(art["lr_model"].predict_proba(X_tfidf)[0, 1]),
        "Word2Vec + LSTM": float(art["lstm_model"].predict(X_seq, verbose=0)[0, 0]),
        "Word2Vec + LSTM+CNN": float(
            art["lstm_cnn_model"].predict(X_seq, verbose=0)[0, 0]
        ),
    }

    # Exact feature contributions in Logistic Regression log-odds space: x_i * w_i
    coefs = art["lr_model"].coef_[0]
    feature_names = art["tfidf_vec"].get_feature_names_out()
    row = X_tfidf.tocoo()
    contribs = []
    for idx, val in zip(row.col, row.data):
        contribs.append((feature_names[idx], float(val * coefs[idx])))

    pos_words = sorted([c for c in contribs if c[1] > 0], key=lambda x: -x[1])[:8]
    neg_words = sorted([c for c in contribs if c[1] < 0], key=lambda x: x[1])[:8]

    return {
        "clean_text": clean,
        "probs": probs,
        "pos_words": pos_words,
        "neg_words": neg_words,
    }


def main() -> None:
    st.set_page_config(
        page_title="IMDb Sentiment Mining Dashboard",
        page_icon="🎬",
        layout="wide",
    )

    art = load_artifacts()
    best_model = art["config"].get("best_model", "Logistic Regression")
    model_names = list(MODEL_COLUMNS.keys())
    default_idx = model_names.index(best_model) if best_model in model_names else 0

    # --- Sidebar ---
    st.sidebar.header("Data & Model Controls")
    data_source = st.sidebar.radio(
        "Data source",
        options=[
            "Bundled reviews.csv",
            "IMDb Review Page Link",
            "Upload .html or .csv",
        ],
        index=0,
    )

    selected_model = st.sidebar.selectbox(
        "Active sentiment model",
        options=model_names,
        index=default_idx,
        help=f"Defaults to the best test macro-F1 model ({best_model}).",
    )

    limit_choice = st.sidebar.selectbox(
        "Max reviews to load",
        options=[25, 100, 200, 500, 1000, 2000, "All"],
        index=3,
        help="Cap how many reviews are loaded/scraped and scored so the dashboard stays fast.",
    )
    max_reviews = None if limit_choice == "All" else int(limit_choice)

    if data_source == "IMDb Review Page Link":
        url_input = st.sidebar.text_input(
            "IMDb movie or reviews URL",
            value=st.session_state.get("imdb_url_input", ""),
            placeholder="https://www.imdb.com/title/tt33764258/reviews/",
        )
        fetch_clicked = st.sidebar.button("Fetch & Analyze URL", type="primary")
        if fetch_clicked:
            st.session_state["imdb_url_input"] = url_input.strip()
            st.session_state["active_imdb_url"] = url_input.strip()

        active_url = st.session_state.get("active_imdb_url", "").strip()
        if not active_url:
            st.info(
                "Paste an IMDb movie or reviews URL in the sidebar (for example "
                "`https://www.imdb.com/title/tt33764258/reviews/`) and click **Fetch & Analyze URL**."
            )
            st.stop()

        source_label = active_url
        try:
            df, total_available = load_and_score_url(active_url, max_reviews=max_reviews)
        except Exception as exc:
            st.error(f"Could not fetch reviews from IMDb URL: {exc}")
            st.stop()

    elif data_source == "Upload .html or .csv":
        uploaded = st.sidebar.file_uploader(
            "Upload saved IMDb .html or .csv",
            type=["html", "htm", "csv"],
            help="HTML files are parsed with parse_html() from imdb_extract.py.",
        )
        if uploaded is None:
            st.info("Upload a saved IMDb `.html` or `.csv` file in the sidebar, or switch to **Bundled reviews.csv**.")
            st.stop()
        ext = uploaded.name.rsplit(".", 1)[-1].lower()
        source_kind = "html" if ext in {"html", "htm"} else "csv"
        source_label = uploaded.name
        try:
            df, total_available = load_and_score_source(
                source_kind,
                uploaded.getvalue(),
                uploaded.name,
                max_reviews=max_reviews,
            )
        except Exception as exc:
            st.error(f"Could not process '{uploaded.name}': {exc}")
            st.stop()

    else:
        source_label = "reviews.csv (The Odyssey, 2026)"
        df, total_available = load_and_score_source(
            "default", None, "reviews.csv", max_reviews=max_reviews
        )

    if df.empty:
        st.warning("No non-empty reviews were found in the selected input.")
        st.stop()

    prob_col = MODEL_COLUMNS[selected_model]
    probs = df[prob_col].astype(float)

    st.sidebar.markdown("---")
    st.sidebar.metric("Loaded reviews", f"{len(df):,} / {total_available:,}")
    if "rating" in df.columns and df["rating"].notna().any():
        rated_n = int(df["rating"].notna().sum())
        st.sidebar.metric("Rated reviews", f"{rated_n:,}")
    if "movie" in df.columns and df["movie"].dropna().any():
        st.sidebar.caption(f"Movie: {df['movie'].dropna().iloc[0]}")
    st.sidebar.caption(f"Source: {source_label}")

    # --- Header & Domain-Shift Note ---
    st.title("IMDb Review Sentiment Mining Dashboard")
    st.info(
        "**Scope & Domain Note:** All models, vectorizers, and LDA topics were trained "
        "exclusively on IMDb user reviews of **The Odyssey (2026)**. If you upload reviews "
        "for another movie, predicted scores may be less reliable due to vocabulary and domain shift."
    )

    # --- 1. Overall Score & Sanity Check ---
    overall_score = float(probs.mean())
    band = overall_score_band(overall_score)

    st.subheader(f"Overall Movie Sentiment Score — {selected_model}")
    kpi1, kpi2, kpi3, kpi4 = st.columns([1.4, 1.1, 1.1, 1.4])
    with kpi1:
        st.metric(
            label="Predicted Score (0.00 – 1.00)",
            value=f"{overall_score:.3f}",
            delta=f"{overall_score * 10:.2f} / 10",
            delta_color="off",
        )
        st.progress(min(max(overall_score, 0.0), 1.0))
        st.caption(f"Descriptive band: **{band}** (<0.40 negative, 0.40–0.60 mixed, >0.60 positive)")

    with kpi2:
        if "rating" in df.columns and df["rating"].notna().any():
            mean_rating = float(df["rating"].dropna().mean())
            st.metric(
                label="IMDb Mean Rating / 10 (Sanity Check)",
                value=f"{mean_rating / 10.0:.3f}",
                delta=f"{mean_rating:.2f} / 10",
                delta_color="off",
            )
        else:
            st.metric("IMDb Mean Rating / 10", "N/A")

    with kpi3:
        pos_pct = float((probs > 0.60).mean() * 100)
        neu_pct = float(((probs >= 0.40) & (probs <= 0.60)).mean() * 100)
        neg_pct = float((probs < 0.40).mean() * 100)
        st.metric("Positive (>0.60)", f"{pos_pct:.1f}%")
        st.caption(f"Mixed (0.40–0.60): {neu_pct:.1f}% | Negative (<0.40): {neg_pct:.1f}%")

    with kpi4:
        per_model_rows = [
            {
                "Model": m_name,
                "Mean P(pos)": round(float(df[col].mean()), 3),
                "Out of 10": round(float(df[col].mean()) * 10, 2),
            }
            for m_name, col in MODEL_COLUMNS.items()
        ]
        st.dataframe(pd.DataFrame(per_model_rows), hide_index=True, width="stretch")

    # --- 2. Sentiment Percentages & Score Histogram ---
    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Sentiment Breakdown (Predicted Probability Bands)")
        fig_bar, ax_bar = plt.subplots(figsize=(6, 3.6))
        labels = ["Negative (<0.40)", "Neutral / Mixed (0.40–0.60)", "Positive (>0.60)"]
        vals = [neg_pct, neu_pct, pos_pct]
        colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
        bars = ax_bar.bar(labels, vals, color=colors, edgecolor="#333333", linewidth=0.6)
        ax_bar.set_ylabel("Percentage of Reviews (%)")
        ax_bar.set_ylim(0, max(vals + [10]) * 1.15)
        for b, v in zip(bars, vals):
            ax_bar.text(
                b.get_x() + b.get_width() / 2,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with c_right:
        st.subheader("Distribution of Per-Review Scores")
        fig_hist, ax_hist = plt.subplots(figsize=(6, 3.6))
        ax_hist.hist(probs, bins=25, color="#3b82f6", edgecolor="white", alpha=0.85)
        ax_hist.axvline(0.40, color="#d9534f", linestyle="--", linewidth=1.2, label="0.40")
        ax_hist.axvline(0.60, color="#5cb85c", linestyle="--", linewidth=1.2, label="0.60")
        ax_hist.axvline(overall_score, color="#111827", linestyle="-", linewidth=1.5, label=f"Mean ({overall_score:.2f})")
        ax_hist.set_xlabel("Predicted P(positive)")
        ax_hist.set_ylabel("Number of Reviews")
        ax_hist.legend(fontsize=8)
        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    # --- 3. Model Comparison Table ---
    st.markdown("---")
    st.subheader("Test-Set Model Evaluation Comparison (Held-Out 20% Split)")
    st.caption(
        "Note: Always predicting 'positive' gives ~78.3% accuracy due to class imbalance, "
        "so models are compared primarily by **Macro-F1**, **Negative-Class Recall/F1**, and **ROC-AUC**."
    )
    st.dataframe(art["metrics_df"], hide_index=True, width="stretch")

    # --- 4. Frequent Words, Bigrams, Word Cloud, LDA Topics ---
    st.markdown("---")
    st.subheader("Corpus Text Analysis & LDA Topics")
    t1, t2, t3 = st.columns([1, 1, 1.1])

    clean_tuple = tuple(df["clean_text"].fillna("").astype(str).tolist())

    with t1:
        st.markdown("**Top 15 Unigrams**")
        uni_df = get_top_ngrams(clean_tuple, (1, 1), top_n=15)
        if not uni_df.empty:
            fig_u, ax_u = plt.subplots(figsize=(5, 4.2))
            u_plot = uni_df.iloc[::-1]
            ax_u.barh(u_plot["term"], u_plot["count"], color="#2563eb")
            ax_u.set_xlabel("Frequency")
            fig_u.tight_layout()
            st.pyplot(fig_u)
            plt.close(fig_u)

    with t2:
        st.markdown("**Top 15 Bigrams**")
        bi_df = get_top_ngrams(clean_tuple, (2, 2), top_n=15)
        if not bi_df.empty:
            fig_b, ax_b = plt.subplots(figsize=(5, 4.2))
            b_plot = bi_df.iloc[::-1]
            ax_b.barh(b_plot["term"], b_plot["count"], color="#0d9488")
            ax_b.set_xlabel("Frequency")
            fig_b.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

    with t3:
        st.markdown("**Corpus Word Cloud**")
        wc_arr = build_wordcloud_array(clean_tuple)
        if wc_arr is not None:
            fig_wc, ax_wc = plt.subplots(figsize=(5.5, 4.2))
            ax_wc.imshow(wc_arr, interpolation="bilinear")
            ax_wc.axis("off")
            fig_wc.tight_layout()
            st.pyplot(fig_wc)
            plt.close(fig_wc)

    st.markdown("**Fitted LDA Topics (from The Odyssey Training Corpus)**")
    lda_terms = np.array(art["lda_vec"].get_feature_names_out())
    topic_names = art["config"].get("lda_topic_names", {})
    topic_rows = []
    for tid, comp in enumerate(art["lda_model"].components_):
        top_idx = comp.argsort()[-10:][::-1]
        topic_rows.append(
            {
                "Topic": f"Topic {tid + 1}",
                "Interpretation": topic_names.get(str(tid), f"Topic {tid + 1}"),
                "Top 10 Words": ", ".join(lda_terms[top_idx]),
            }
        )
    st.dataframe(pd.DataFrame(topic_rows), hide_index=True, width="stretch")

    # --- 5. Sentiment Over Time ---
    st.markdown("---")
    st.subheader("Sentiment Over Time (Weekly Mean Predicted Score)")
    if "date" in df.columns and df["date"].notna().any():
        time_df = df.copy()
        time_df["parsed_date"] = pd.to_datetime(time_df["date"], errors="coerce")
        time_df = time_df.dropna(subset=["parsed_date"])
        if not time_df.empty:
            weekly = (
                time_df.set_index("parsed_date")
                .resample("W")
                .agg(mean_prob=(prob_col, "mean"), count=(prob_col, "size"))
                .dropna()
            )
            fig_t, ax_t = plt.subplots(figsize=(10, 3.3))
            ax_t.plot(
                weekly.index,
                weekly["mean_prob"],
                marker="o",
                color="#2563eb",
                linewidth=2,
                label=f"Weekly mean P(pos) ({selected_model})",
            )
            ax_t.axhline(0.5, color="#9ca3af", linestyle="--", linewidth=1)
            ax_t.set_ylim(0, 1)
            ax_t.set_ylabel("Mean P(positive)")
            ax_t.set_xlabel("Week")
            ax_t2 = ax_t.twinx()
            ax_t2.bar(
                weekly.index,
                weekly["count"],
                width=4.0,
                alpha=0.18,
                color="#64748b",
                label="Review count",
            )
            ax_t2.set_ylabel("Weekly review count")
            ax_t.legend(loc="upper left", fontsize=8)
            fig_t.tight_layout()
            st.pyplot(fig_t)
            plt.close(fig_t)
        else:
            st.info("No parseable dates found in the uploaded data.")
    else:
        st.info("No 'date' column available to plot sentiment over time.")

    # --- 6. Similar Reviews Panel ---
    st.markdown("---")
    st.subheader("Find Similar Reviews (TF-IDF Cosine Similarity)")
    preview_options = []
    for i, row in df.iterrows():
        title_part = str(row.get("title") or "").strip() or "(no title)"
        rating_part = (
            f"{int(row['rating'])}/10"
            if "rating" in df.columns and pd.notna(row.get("rating"))
            else "unrated"
        )
        snippet = str(row["text"])[:70].replace("\n", " ")
        preview_options.append(f"[{i}] ({rating_part}) {title_part} — {snippet}...")

    selected_idx = st.selectbox(
        "Pick a reference review:",
        options=list(range(len(df))),
        format_func=lambda idx: preview_options[idx],
    )

    ref_row = df.iloc[selected_idx]
    st.markdown(f"**Selected Review:** {ref_row['text']}")

    if len(df) > 1:
        tfidf_mat = compute_tfidf_matrix(clean_tuple)
        sims = cosine_similarity(tfidf_mat[selected_idx], tfidf_mat).ravel()
        sims[selected_idx] = -1.0
        top_k = min(5, len(df) - 1)
        top_indices = np.argsort(sims)[::-1][:top_k]

        sim_records = []
        for idx in top_indices:
            r = df.iloc[idx]
            sim_records.append(
                {
                    "Similarity": round(float(sims[idx]), 4),
                    "Rating": int(r["rating"]) if "rating" in df.columns and pd.notna(r.get("rating")) else None,
                    "Model P(pos)": round(float(r[prob_col]), 3),
                    "Title": r.get("title", ""),
                    "Review Excerpt": str(r["text"])[:320] + ("..." if len(str(r["text"])) > 320 else ""),
                }
            )
        st.dataframe(pd.DataFrame(sim_records), hide_index=True, width="stretch")

    # --- 7. Try a New Review Box ---
    st.markdown("---")
    st.subheader("Try a New Review")
    sample_text = st.text_area(
        "Paste or write a movie review to score:",
        value="Visually breathtaking cinematography and a gripping score, though the pacing dragged in the middle and the sound mixing drowned out some dialogue.",
        height=110,
    )

    if st.button("Analyze Review", type="primary") or sample_text.strip():
        if not sample_text.strip():
            st.warning("Please enter some review text.")
        else:
            res = predict_single_review(sample_text, art)
            active_prob = res["probs"][selected_model]
            desc = review_sentiment_description(active_prob)

            r1, r2 = st.columns([1.2, 1.8])
            with r1:
                st.metric(
                    f"{selected_model} Score",
                    f"{active_prob:.3f}",
                    delta=desc,
                    delta_color="off",
                )
                st.progress(min(max(active_prob, 0.0), 1.0))
                st.markdown("**Scores across all models:**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Model": m, "P(positive)": round(p, 3), "Band": review_sentiment_description(p)}
                            for m, p in res["probs"].items()
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )

            with r2:
                st.markdown("**Words pushing the Logistic Regression prediction:**")
                p_col, n_col = st.columns(2)
                with p_col:
                    st.markdown("*Positive drivers (+log-odds)*")
                    if res["pos_words"]:
                        st.dataframe(
                            pd.DataFrame(res["pos_words"], columns=["Term", "Contribution"]),
                            hide_index=True,
                            width="stretch",
                        )
                    else:
                        st.caption("No positive-weight vocabulary terms matched.")
                with n_col:
                    st.markdown("*Negative drivers (-log-odds)*")
                    if res["neg_words"]:
                        st.dataframe(
                            pd.DataFrame(res["neg_words"], columns=["Term", "Contribution"]),
                            hide_index=True,
                            width="stretch",
                        )
                    else:
                        st.caption("No negative-weight vocabulary terms matched.")


if __name__ == "__main__":
    main()
