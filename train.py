"""
train.py
End-to-end training pipeline for IMDB sentiment analysis using a Bidirectional LSTM.

Pipeline:
  1. Load data/IMDB Dataset.csv
  2. Clean review text (utils.clean_text)
  3. Train/val/test split
  4. Tokenize + pad sequences
  5. Build and train a Bidirectional LSTM
  6. Evaluate on the held-out test set (accuracy, precision, recall, F1, confusion matrix)
  7. Save the trained model, tokenizer, and diagnostic plots

Usage:
    python train.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from utils import clean_text, VOCAB_SIZE, MAX_LEN, EMBEDDING_DIM, OOV_TOKEN, MODEL_PATH, TOKENIZER_PATH

DATA_PATH = "data/IMDB Dataset.csv"
PLOTS_DIR = "plots"
MODELS_DIR = "models"
RANDOM_STATE = 42
EPOCHS = 15
BATCH_SIZE = 128

for d in (PLOTS_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    print(f"Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"])
    df["label"] = (df["sentiment"] == "positive").astype(int)
    print(f"Loaded {len(df)} reviews after dropping duplicates/NaNs.")
    print(df["sentiment"].value_counts())
    return df


def plot_data_distribution(df: pd.DataFrame):
    plt.figure(figsize=(5, 4))
    sns.countplot(x="sentiment", data=df, palette=["#e74c3c", "#2ecc71"])
    plt.title("Class Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/data_distribution.png", dpi=150)
    plt.close()


def build_model(vocab_size: int, embedding_dim: int, max_len: int) -> Sequential:
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.4),
        Bidirectional(LSTM(32)),
        Dropout(0.4),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/training_curves.png", dpi=150)
    plt.close()


def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
    )
    plt.title("Confusion Matrix - LSTM")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    plot_data_distribution(df)

    print("Cleaning text ...")
    df["clean_review"] = df["review"].apply(clean_text)

    # 80 / 10 / 10 train / val / test split, stratified on label
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"]
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Tokenize (fit only on training data to avoid leakage)
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(train_df["clean_review"])

    def to_padded(series):
        seqs = tokenizer.texts_to_sequences(series)
        return pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    X_train, X_val, X_test = to_padded(train_df["clean_review"]), to_padded(val_df["clean_review"]), to_padded(test_df["clean_review"])
    y_train, y_val, y_test = train_df["label"].values, val_df["label"].values, test_df["label"].values

    model = build_model(VOCAB_SIZE, EMBEDDING_DIM, MAX_LEN)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]

    print("Training ...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_curves(history)

    print("Evaluating on held-out test set ...")
    y_prob = model.predict(X_test, batch_size=BATCH_SIZE).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"Test Precision: {prec:.4f}")
    print(f"Test Recall   : {rec:.4f}")
    print(f"Test F1-score : {f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    plot_confusion(y_test, y_pred)

    # Persist final artifacts (ModelCheckpoint already saved the best epoch,
    # this call ensures the file reflects restore_best_weights state too)
    model.save(MODEL_PATH)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    print(f"Saved model to '{MODEL_PATH}'")
    print(f"Saved tokenizer to '{TOKENIZER_PATH}'")
    print(f"Saved plots to '{PLOTS_DIR}/'")


if __name__ == "__main__":
    main()
