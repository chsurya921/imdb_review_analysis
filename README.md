# IMDb Review Sentiment Mining — *The Odyssey (2026)*

An end-to-end university text-mining project built strictly with course-syllabus NLP, machine learning, and deep learning techniques on 5,441 real IMDb user reviews for **The Odyssey (2026)**.

## Project Structure

- [project.ipynb](project.ipynb) — Fully executed 10-section Jupyter notebook covering data acquisition, RegEx/string cleaning, NLTK preprocessing & POS tagging, integer encoding/padding/`to_categorical`, hand-calculated vs. `sklearn` TF-IDF & cosine similarity, K-Means/LSA/LDA topic modeling, Word2Vec (CBOW & Skip-Gram), Naive Bayes, Logistic Regression, Keras LSTM, Keras LSTM+CNN, evaluation, neutral-review scoring, error analysis, and overall movie score.
- [text_utils.py](text_utils.py) — Shared text cleaning, negation-preserving stop-word filtering, lemmatization, and descriptive score-band utilities imported by both the notebook and the dashboard.
- [imdb_extract.py](imdb_extract.py) — IMDb scraper & saved-HTML parser (`parse_html(html) -> DataFrame`).
- [app.py](app.py) — Streamlit interactive dashboard (loads saved artifacts from `artifacts/`, never retrains).
- [reviews.csv](reviews.csv) — Raw dataset of 5,441 IMDb reviews.
- `artifacts/` — Saved vectorizers, Keras tokenizer, Multinomial NB, Logistic Regression, Keras `.keras` LSTM & LSTM+CNN models, LDA model + vectorizer, `metrics.csv`, `reviews_scored.csv`, and `config.json`.
- [requirements.txt](requirements.txt) — Dashboard & inference dependencies (uses `tensorflow-cpu` on Linux for fast cloud deploys).
- [requirements-notebook.txt](requirements-notebook.txt) — Extra dependencies (`gensim`, `seaborn`, `jupyterlab`, `playwright`) for running `project.ipynb` and local IMDb scraping.

## Setup & Run Instructions

### 1. Install Dependencies
For the Streamlit dashboard:
```bash
pip install -r requirements.txt
```
If you also want to re-run `project.ipynb` or `imdb_extract.py --url`:
```bash
pip install -r requirements.txt -r requirements-notebook.txt
```
*(Tested on Python 3.13. Note for **Streamlit Community Cloud**: choose **Python 3.13** or **3.12** under **Advanced settings** when deploying, as TensorFlow does not yet support Python 3.14.)*

### 2. Download Required NLTK Data
```bash
python3 -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng
```
*(On macOS with Python.org builds, if you encounter an `SSL: CERTIFICATE_VERIFY_FAILED` error, prefix the command with `SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())")` or run macOS Python's `Install Certificates.command`.)*

### 3. (Optional) Re-execute the Notebook
`project.ipynb` is already executed with all outputs saved. To re-run it from scratch and regenerate `artifacts/`:
```bash
jupyter nbconvert --to notebook --execute --inplace project.ipynb
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser. You can explore the bundled *The Odyssey (2026)* reviews, upload another saved IMDb `.html` or `.csv` file in the sidebar, inspect similar reviews, and test custom review text interactively.

cd /Users/surya/Downloads/human+activity+recognition+using+smartphones
python3 imdb_extract.py --url "https://www.imdb.com/title/<MOVIE_ID>/reviews/" --show --max-reviews 500 --out movie_reviews.csv
