# SMS Spam Detection

An NLP project that classifies SMS messages as **Spam** or **Ham (not spam)** using TF-IDF vectorization and Logistic Regression.

Built as an induction task for the **DataByte Club**.

## Problem Statement

Given a raw SMS message, predict whether it is spam or legitimate ("ham"), using classical NLP preprocessing and machine learning rather than deep learning.

## Dataset

[SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,574 SMS messages labeled as spam or ham.

## Pipeline

```
Raw SMS Dataset
      │
      ▼
Exploratory Data Analysis (class balance, message length, word frequency)
      │
      ▼
Text Preprocessing (lowercase → remove URLs/punctuation/numbers → tokenize → remove stopwords → stem)
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Train/Test Split (stratified, 80/20)
      │
      ▼
Logistic Regression
      │
      ▼
Evaluation (accuracy, precision, recall, F1, confusion matrix)
      │
      ▼
Prediction on new SMS
```

## Results

| Metric | Baseline model | `class_weight='balanced'` |
|---|---|---|
| Accuracy | 0.96 | 0.98 |
| Spam Precision | 0.97 | 0.89 |
| Spam Recall | 0.68 | 0.92 |
| Spam F1 | 0.80 | 0.91 |

The baseline model is conservative — high precision but misses ~32% of spam (low recall). Using `class_weight='balanced'` trades a bit of precision for substantially better recall, and comes out ahead on every metric here.

## Project Structure

```
sms-spam-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── SMSSpamCollection.tsv
└── notebooks/
    └── sms_spam_detection.ipynb
```

## Tech Stack

- **Language:** Python 3.12.1
- **Data handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **NLP:** NLTK (tokenization, stopwords, stemming), regex
- **Modeling:** scikit-learn (TF-IDF Vectorizer, Logistic Regression, train_test_split, metrics)
