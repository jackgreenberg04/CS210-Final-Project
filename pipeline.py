
# COPY AND PASTE INTO TERMINAL TO RUN THE PIPELINE: source .venv/bin/activate
# python3 pipeline.py

# Intructions: 
# source .venv/bin/activate
# python3 pipeline.py #


import json
from datetime import datetime

import pandas as pd
from sqlalchemy import create_engine, text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# Configuration File

DB_URL = "postgresql+psycopg2://postgres:spamdbpass@localhost:5432/spamdb"
DATA_PATH = "SMSSpamCollection.csv"

engine = create_engine(DB_URL)


# SCHEMA / SETUP 

def create_tables():
    """Create tables in Postgres (if not already created)."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS raw_emails (
        id              SERIAL PRIMARY KEY,
        dataset_source  TEXT NOT NULL,
        label_raw       TEXT NOT NULL,
        subject         TEXT,
        body            TEXT NOT NULL,
        received_at     TIMESTAMP,
        metadata        JSONB
    );

    CREATE TABLE IF NOT EXISTS processed_emails (
        email_id            INTEGER PRIMARY KEY REFERENCES raw_emails(id) ON DELETE CASCADE,
        label               BOOLEAN NOT NULL,
        subject_clean       TEXT,
        body_clean          TEXT,
        num_chars           INTEGER,
        num_words           INTEGER,
        num_links           INTEGER,
        has_reply_prefix    BOOLEAN,
        has_forward_prefix  BOOLEAN
    );

    CREATE TABLE IF NOT EXISTS model_runs (
        id          SERIAL PRIMARY KEY,
        model_name  TEXT NOT NULL,
        created_at  TIMESTAMP NOT NULL DEFAULT NOW(),
        params      TEXT,
        notes       TEXT
    );

    CREATE TABLE IF NOT EXISTS predictions (
        model_run_id    INTEGER REFERENCES model_runs(id) ON DELETE CASCADE,
        email_id        INTEGER REFERENCES raw_emails(id) ON DELETE CASCADE,
        y_true          BOOLEAN,
        y_pred          BOOLEAN,
        proba_spam      DOUBLE PRECISION,
        PRIMARY KEY (model_run_id, email_id)
    );
    """
    with engine.begin() as conn:
        conn.execute(text(schema_sql))
    print("[+] Tables ensured.")


# Raw Data

def load_raw_emails_from_csv():
    """
    Load SMS Spam Collection into raw_emails table.
    File is tab-separated, no header: <label>\t<message>
    """
    df = pd.read_csv(
        DATA_PATH,
        encoding="latin-1",
        sep="\t",
        header=None,
        names=["label_raw", "body"],
    )

    df = df[["label_raw", "body"]]

    df["dataset_source"] = "sms_spam_collection"
    df["subject"] = None
    df["received_at"] = None
    df["metadata"] = None

    df = df[
        ["dataset_source", "label_raw", "subject", "body", "received_at", "metadata"]
    ]

    with engine.begin() as conn:
        df.to_sql("raw_emails", conn, if_exists="append", index=False)

    print(f"[+] Loaded {len(df)} rows into raw_emails.")


# PROCESS & LABEL DATA

def build_processed_emails():
    """
    Read raw_emails from DB, compute basic features, save to processed_emails.
    Only processes rows that don't already exist in processed_emails.
    """
    query = """
        SELECT r.*
        FROM raw_emails r
        LEFT JOIN processed_emails p ON r.id = p.email_id
        WHERE p.email_id IS NULL
    """
    df = pd.read_sql(query, engine)

    if df.empty:
        print("[*] No new raw emails to process.")
        return

    # LABEL THESE
    df["label"] = df["label_raw"].str.lower().eq("spam")

    # Clean the text
    text_series = df["body"].fillna("").astype(str)
    df["body_clean"] = text_series.str.lower()
    df["subject_clean"] = df["subject"].fillna("").str.lower()

    # Basic features
    df["num_chars"] = text_series.str.len()
    df["num_words"] = text_series.str.split().str.len()
    df["num_links"] = text_series.str.count(r"http[s]?://")
    df["has_reply_prefix"] = text_series.str.startswith("re:")
    df["has_forward_prefix"] = text_series.str.startswith("fw:")

    processed = df[
        [
            "id",
            "label",
            "subject_clean",
            "body_clean",
            "num_chars",
            "num_words",
            "num_links",
            "has_reply_prefix",
            "has_forward_prefix",
        ]
    ].rename(columns={"id": "email_id"})

    with engine.begin() as conn:
        processed.to_sql("processed_emails", conn, if_exists="append", index=False)

    print(f"[+] Processed {len(processed)} emails into processed_emails.")


# EVALUATION 

def train_and_evaluate(model_name="NaiveBayes_and_LogReg_TFIDF"):
    """
    Pull processed_emails from DB, train Naive Bayes + Logistic Regression
    on TF-IDF features, evaluate, and store predictions in DB.
    """
    df = pd.read_sql("SELECT * FROM processed_emails", engine)

    if df.empty:
        raise RuntimeError(
            "No processed_emails in DB. Run build_processed_emails() first."
        )

    X_text = df["body_clean"].fillna("").astype(str)
    y = df["label"].astype(bool)

    X_train_text, X_test_text, y_train, y_test, train_ids, test_ids = train_test_split(
        X_text,
        y,
        df["email_id"],
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # ---- Model 1: Naive Bayes ---- #
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_preds = nb.predict(X_test)
    nb_proba = nb.predict_proba(X_test)[:, 1]

    nb_metrics = compute_metrics(y_test, nb_preds)
    print("\n[Naive Bayes] Metrics:", nb_metrics)

    nb_run_id = log_model_run(
        model_name="NaiveBayes_TFIDF",
        params={
            "vectorizer": vectorizer.get_params(),
            "model": nb.get_params(),
        },
        notes=json.dumps(nb_metrics),
    )
    log_predictions(nb_run_id, test_ids, y_test, nb_preds, nb_proba)

    # ---- Model 2: Logistic Regression ---- #
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]

    lr_metrics = compute_metrics(y_test, lr_preds)
    print("\n[Logistic Regression] Metrics:", lr_metrics)

    lr_run_id = log_model_run(
        model_name="LogisticRegression_TFIDF",
        params={
            "vectorizer": vectorizer.get_params(),
            "model": lr.get_params(),
        },
        notes=json.dumps(lr_metrics),
    )
    log_predictions(lr_run_id, test_ids, y_test, lr_preds, lr_proba)

    print("\n[+] Training complete and logged to DB.")


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm,
    }


# Data Base

def log_model_run(model_name, params, notes=None):
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO model_runs (model_name, params, notes)
                VALUES (:name, :params, :notes)
                RETURNING id;
                """
            ),
            {
                "name": model_name,
                "params": json.dumps(params, default=str),
                "notes": notes,
            },
        )
        run_id = result.scalar_one()
    print(f"[+] Logged model_run id={run_id} for {model_name}")
    return run_id


def log_predictions(model_run_id, email_ids, y_true, y_pred, proba_spam):
    df = pd.DataFrame(
        {
            "model_run_id": model_run_id,
            "email_id": list(email_ids),
            "y_true": list(y_true),
            "y_pred": list(y_pred),
            "proba_spam": list(proba_spam),
        }
    )
    with engine.begin() as conn:
        df.to_sql("predictions", conn, if_exists="append", index=False)
    print(f"[+] Logged {len(df)} predictions for model_run_id={model_run_id}.")


# Main

if __name__ == "__main__":
    create_tables()
    load_raw_emails_from_csv()
    build_processed_emails()
    train_and_evaluate()
