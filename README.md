# Sentiment Analysis Using Natural Language Processing and Machine Learning

A complete sentiment analysis project for Twitter and Reddit text, built with Python, scikit-learn, NLTK, and Streamlit.

## Project Overview

This project analyzes social media text and classifies sentiment as **Positive**, **Negative**, or **Neutral**. It includes dataset inspection/cleaning, exploratory data analysis, text preprocessing, machine learning model training/evaluation, and a Streamlit web application.

## Dataset

- **Source**: Twitter and Reddit Sentimental Analysis Dataset (Kaggle)
- **Expected original files**: `Twitter_Data.csv`, `Reddit_Data.csv` (or equivalent files from the download)
- **Original data location**: place downloaded files in `data/original/`
- **Processed outputs** (generated):
  - `data/twitter_clean.json`
  - `data/reddit_clean.json`
  - `data/sentiment_dataset.json`

> The project inspects actual columns and labels before mapping. It does not guess label meanings or fabricate data.

## Project Structure

```text
Sentiment_Analysis/
│
├── data/
│   ├── original/                  # Original Kaggle files (preserved)
│   ├── twitter_clean.json         # Generated
│   ├── reddit_clean.json          # Generated
│   └── sentiment_dataset.json     # Generated
│
├── notebooks/
│   └── sentiment_analysis.ipynb   # EDA notebook
│
├── models/
│   ├── sentiment_model.joblib     # Generated trained model artifact
│   └── evaluation_results.json    # Generated evaluation metrics
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py         # Dataset inspection, cleaning, JSON export
│   ├── preprocessing.py           # Reusable text preprocessing
│   ├── train_model.py             # Model training, comparison, artifact saving
│   └── evaluate_model.py          # Evaluate saved model
│
├── app.py                         # Streamlit application
├── requirements.txt
├── README.md
├── .gitignore
└── packages.txt
```

## Technologies Used

- Python
- Pandas, NumPy
- NLTK
- Scikit-learn
- Matplotlib, Seaborn, WordCloud
- Streamlit
- Joblib
- Jupyter Notebook

## Setup (Windows PowerShell)

1. **Open PowerShell** and go to the project directory:

```powershell
cd C:\Users\Dusa\Documents\Sentiment_Analysis
```

2. **Create and activate a virtual environment** (if you don't already have one):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

3. **Install dependencies**:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. **Download NLTK resources** (first run; also handled automatically by code):

```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Add the Dataset

Place the downloaded Kaggle dataset files into:

```text
data/original/
```

Example:
- `data/original/Twitter_Data.csv`
- `data/original/Reddit_Data.csv`

Do not delete or overwrite the original files.

## Run the Pipeline

1. **Process and clean data** (creates JSON files in `data/`):

```powershell
python -m src.data_processing
```

2. **Train and evaluate models** (creates `models/sentiment_model.joblib` and `models/evaluation_results.json`):

```powershell
python -m src.train_model
```

3. **(Optional) Evaluate saved model**:

```powershell
python -m src.evaluate_model
```

4. **Run the Streamlit app**:

```powershell
streamlit run app.py
```

5. **Open the notebook**:

```powershell
jupyter notebook notebooks/sentiment_analysis.ipynb
```

## Streamlit App Features

- **Home / Dashboard**: project intro, total records, sentiment distribution, model performance, source stats.
- **Sentiment Prediction**: input text, predicted sentiment, confidence/probability where supported, example samples.
- **Dataset Explorer**: sample records, sentiment/source filters, distribution chart.
- **Model Performance**: model comparison, metrics, confusion matrix, classification report.
- **About Project**: objectives, technologies, dataset info, methodology.

## Model Details

- **Models compared**: Logistic Regression, Multinomial Naive Bayes, Linear Support Vector Machine
- **Vectorization**: TF-IDF (`ngram_range=(1,2)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`)
- **Split**: stratified train/test split (where possible), `random_state=42`
- **Leakage prevention**: TF-IDF is fit inside scikit-learn pipelines on training data only
- **Selection metric**: weighted F1-score (tie-break by accuracy)

## Deployment (Streamlit Community Cloud)

1. **Push to GitHub** (see commands below). Ensure `app.py`, `requirements.txt`, `src/`, and required data/model artifacts are included as needed.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app**.
4. Select your repository, branch (usually `main`), and main file path: `app.py`.
5. Deploy. Streamlit will install dependencies from `requirements.txt`.

### Notes for Deployment

- **Do not upload secrets**. If you add secrets later, use Streamlit secrets management.
- **Large files**: GitHub has file size limits. If `data/sentiment_dataset.json` or `models/sentiment_model.joblib` are too large:
  - Use **Git LFS** for large artifacts, or
  - Host artifacts externally (e.g., cloud storage/Hugging Face) and download them at app startup with proper caching, or
  - Deploy a lightweight demo model/dataset subset (clearly documented). For academic submission, prefer including the real artifacts when possible.
- Ensure `packages.txt` contains any required system packages (this project includes `python3-dev` as a safe default).

## GitHub Upload (PowerShell)

```powershell
cd C:\Users\Dusa\Documents\Sentiment_Analysis
git init
git add .
git commit -m "Initial sentiment analysis project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

If the repo already exists locally, skip `git init` and set/update the remote as needed.

## Testing Checklist

- [ ] `data/sentiment_dataset.json` loads and contains valid records
- [ ] Sentiment labels are only `positive`, `negative`, `neutral`
- [ ] `python -m src.data_processing` runs successfully on the real dataset
- [ ] `python -m src.train_model` trains and saves artifacts
- [ ] `python -m src.evaluate_model` reports metrics
- [ ] `streamlit run app.py` starts and predictions work

## Notes

- Original Kaggle datasets are preserved in `data/original/`.
- The app loads the saved model artifact; it does not retrain on startup.
- Evaluation metrics reported by the app/notebook come from actual training runs, not fabricated values.
