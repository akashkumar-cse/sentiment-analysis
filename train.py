import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, precision_recall_fscore_support)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, LSTM, Dense, Dropout, SpatialDropout1D)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ─── Configuration ────────────────────────────────────────────────────────────

DATASET_PATH   = "data/IMDB Dataset.csv"
MAX_VOCAB      = 10000    # top N words to keep
MAX_LEN        = 200      # max sequence length (pad/truncate to this)
EMBEDDING_DIM  = 128      # word vector size
LSTM_UNITS     = 64       # LSTM hidden units
BATCH_SIZE     = 64
EPOCHS         = 10
TEST_SIZE      = 0.2
RANDOM_STATE   = 42

# ─── 1. Load & Inspect Data ───────────────────────────────────────────────────

def load_data():
    print("\n[1] Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Shape: {df.shape}")
    print(f"    Columns: {df.columns.tolist()}")
    print(f"    Label distribution:\n{df['sentiment'].value_counts()}")
    print(f"    Null values: {df.isnull().sum().sum()}")
    return df

# ─── 2. Text Preprocessing ────────────────────────────────────────────────────

def clean_text(text):
    """
    Clean raw review text:
    - Remove HTML tags (IMDB reviews contain <br /> tags)
    - Remove special characters and numbers
    - Convert to lowercase
    - Strip extra whitespace
    """
    text = re.sub(r'<.*?>', ' ', text)           # remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)      # keep only letters
    text = text.lower().strip()                   # lowercase
    text = re.sub(r'\s+', ' ', text)              # remove extra spaces
    return text

def preprocess(df):
    print("\n[2] Preprocessing text...")
    df = df.copy()
    df['clean_review'] = df['review'].apply(clean_text)
    df['label'] = (df['sentiment'] == 'positive').astype(int)  # 1=pos, 0=neg

    # Show sample
    print(f"    Sample original: {df['review'].iloc[0][:80]}...")
    print(f"    Sample cleaned:  {df['clean_review'].iloc[0][:80]}...")

    # Average review length after cleaning
    df['word_count'] = df['clean_review'].apply(lambda x: len(x.split()))
    print(f"    Avg word count: {df['word_count'].mean():.0f}")
    print(f"    Max word count: {df['word_count'].max()}")

    return df

# ─── 3. Train/Test Split ──────────────────────────────────────────────────────

def split_data(df):
    print("\n[3] Splitting data...")
    X = df['clean_review'].values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"    Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"    Train pos: {y_train.sum()} | Train neg: {(1-y_train).sum()}")
    return X_train, X_test, y_train, y_test

# ─── 4. Baseline Models (TF-IDF + Classical ML) ──────────────────────────────

def run_baselines(X_train, X_test, y_train, y_test):
    """
    Run two baseline models before LSTM:
    1. Naive Bayes — fast, probabilistic, good NLP baseline
    2. Logistic Regression — linear, strong baseline for text

    Purpose: Show that classical ML is simpler but less accurate.
    LSTM should outperform both.
    """
    print("\n[4] Running baseline models...")

    # TF-IDF vectorization for classical models
    tfidf = TfidfVectorizer(max_features=MAX_VOCAB, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    results = {}

    # Naive Bayes
    print("    Training Naive Bayes...")
    nb = MultinomialNB()
    nb.fit(X_train_tfidf, y_train)
    nb_pred = nb.predict(X_test_tfidf)
    nb_acc  = accuracy_score(y_test, nb_pred)
    p, r, f, _ = precision_recall_fscore_support(y_test, nb_pred, average='binary')
    results['Naive Bayes'] = {'accuracy': nb_acc, 'precision': p, 'recall': r, 'f1': f}
    print(f"    Naive Bayes Accuracy: {nb_acc:.4f}")

    # Logistic Regression
    print("    Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_tfidf, y_train)
    lr_pred = lr.predict(X_test_tfidf)
    lr_acc  = accuracy_score(y_test, lr_pred)
    p, r, f, _ = precision_recall_fscore_support(y_test, lr_pred, average='binary')
    results['Logistic Regression'] = {'accuracy': lr_acc, 'precision': p, 'recall': r, 'f1': f}
    print(f"    Logistic Regression Accuracy: {lr_acc:.4f}")

    return results, tfidf

# ─── 5. Tokenization for LSTM ─────────────────────────────────────────────────

def tokenize(X_train, X_test):
    """
    Convert text to integer sequences for LSTM input.
    Tokenizer builds vocabulary from training data only (no data leakage).
    pad_sequences ensures all sequences are same length (MAX_LEN).
    Shorter sequences are zero-padded, longer ones are truncated.
    """
    print("\n[5] Tokenizing for LSTM...")
    tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train)              # build vocab on train only

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq  = tokenizer.texts_to_sequences(X_test)

    X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, truncating='post', padding='post')
    X_test_pad  = pad_sequences(X_test_seq,  maxlen=MAX_LEN, truncating='post', padding='post')

    vocab_size = min(MAX_VOCAB, len(tokenizer.word_index) + 1)
    print(f"    Vocabulary size: {vocab_size}")
    print(f"    X_train shape: {X_train_pad.shape}")
    print(f"    X_test shape:  {X_test_pad.shape}")

    # Save tokenizer for inference
    with open('models/tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)

    return X_train_pad, X_test_pad, tokenizer, vocab_size

# ─── 6. Build LSTM Model ──────────────────────────────────────────────────────

def build_lstm(vocab_size):
    """
    Architecture:
    Embedding → SpatialDropout → LSTM → Dropout → Dense(sigmoid)

    Embedding:       Maps each word index to a dense 128-dim vector
    SpatialDropout:  Drops entire feature maps (better than regular dropout for sequences)
    LSTM:            Processes word vectors sequentially, maintains hidden state
    Dropout:         Regularization to prevent overfitting
    Dense(sigmoid):  Binary output — probability of positive sentiment
    """
    print("\n[6] Building LSTM model...")
    model = Sequential([
        Embedding(input_dim=vocab_size,
                  output_dim=EMBEDDING_DIM,
                  input_length=MAX_LEN),
        SpatialDropout1D(0.2),
        LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')            # binary classification
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model

# ─── 7. Train LSTM ────────────────────────────────────────────────────────────

def train_lstm(model, X_train, X_test, y_train, y_test):
    print("\n[7] Training LSTM...")

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True,
                      verbose=1),
        ModelCheckpoint('models/best_lstm.keras', monitor='val_accuracy',
                        save_best_only=True, verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    return history

# ─── 8. Evaluate LSTM ────────────────────────────────────────────────────────

def evaluate_lstm(model, X_test, y_test):
    print("\n[8] Evaluating LSTM...")
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred      = (y_pred_prob > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')

    print(f"\n    LSTM Accuracy:  {acc:.4f}")
    print(f"    Precision:      {p:.4f}")
    print(f"    Recall:         {r:.4f}")
    print(f"    F1 Score:       {f:.4f}")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    lstm_result = {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f}
    return lstm_result, y_pred, y_pred_prob

# ─── 9. Plots ─────────────────────────────────────────────────────────────────

def plot_training_curves(history):
    """Training vs validation accuracy and loss — detects overfitting"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('LSTM Training History', fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(history.history['accuracy'],     label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy',   linewidth=2)
    axes[0].axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='90% line')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'],     label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss',   linewidth=2)
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('plots/training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plots/training_curves.png")

def plot_confusion_matrix(y_test, y_pred):
    """Confusion matrix for LSTM"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('LSTM Confusion Matrix', fontsize=13, fontweight='bold')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('plots/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plots/confusion_matrix.png")

def plot_model_comparison(results):
    """Bar chart comparing all three models"""
    models  = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    colors  = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']

    x    = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — Naive Bayes vs Logistic Regression vs LSTM',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.set_ylim(0.7, 1.02)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('plots/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plots/model_comparison.png")

def plot_sentiment_distribution(df):
    """Class distribution — verify balance"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Sentiment count
    df['sentiment'].value_counts().plot(kind='bar', ax=axes[0],
                                         color=['#2196F3', '#4CAF50'], alpha=0.85)
    axes[0].set_title('Sentiment Distribution')
    axes[0].set_xlabel('Sentiment')
    axes[0].set_ylabel('Count')
    axes[0].tick_params(axis='x', rotation=0)

    # Review length distribution
    df['word_count'].plot(kind='hist', bins=50, ax=axes[1],
                          color='#9C27B0', alpha=0.7)
    axes[1].axvline(x=MAX_LEN, color='red', linestyle='--',
                    label=f'MAX_LEN={MAX_LEN}')
    axes[1].set_title('Review Length Distribution')
    axes[1].set_xlabel('Word Count')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('plots/data_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plots/data_distribution.png")

# ─── 10. Inference — Predict New Text ────────────────────────────────────────

def predict_sentiment(text, model, tokenizer):
    """
    Run inference on a single review string.
    Same preprocessing pipeline as training.
    """
    cleaned  = clean_text(text)
    seq      = tokenizer.texts_to_sequences([cleaned])
    padded   = pad_sequences(seq, maxlen=MAX_LEN, truncating='post', padding='post')
    prob     = model.predict(padded, verbose=0)[0][0]
    label    = "POSITIVE" if prob > 0.5 else "NEGATIVE"
    confidence = prob if prob > 0.5 else 1 - prob
    return label, confidence

def run_inference_examples(model, tokenizer):
    print("\n[10] Inference on new reviews:")
    examples = [
        "This movie was absolutely brilliant. The acting was superb and the story was captivating.",
        "Worst film I have ever seen. Complete waste of time and money.",
        "It was okay. Some good parts but overall pretty average.",
        "The director did an amazing job. Highly recommended to everyone.",
        "Terrible plot, bad acting, boring screenplay. Do not watch this."
    ]
    print(f"\n    {'Review':<60} {'Label':<12} {'Confidence'}")
    print("    " + "-"*85)
    for review in examples:
        label, conf = predict_sentiment(review, model, tokenizer)
        short = review[:57] + "..." if len(review) > 57 else review
        print(f"    {short:<60} {label:<12} {conf:.4f}")

# ─── 11. Final Summary ────────────────────────────────────────────────────────

def print_summary(results):
    print("\n" + "="*60)
    print("  FINAL MODEL COMPARISON")
    print("="*60)
    print(f"  {'Model':<25} {'Accuracy':>10} {'F1 Score':>10}")
    print("  " + "-"*47)
    for model_name, metrics in results.items():
        print(f"  {model_name:<25} {metrics['accuracy']:>10.4f} {metrics['f1']:>10.4f}")
    print("="*60)

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  SENTIMENT ANALYSIS — IMDB MOVIE REVIEWS")
    print("  Naive Bayes vs Logistic Regression vs LSTM")
    print("="*60)

    # 1. Load
    df = load_data()

    # 2. Preprocess
    df = preprocess(df)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Baselines
    baseline_results, tfidf = run_baselines(X_train, X_test, y_train, y_test)

    # 5. Tokenize for LSTM
    X_train_pad, X_test_pad, tokenizer, vocab_size = tokenize(X_train, X_test)

    # 6. Build LSTM
    model = build_lstm(vocab_size)

    # 7. Train
    history = train_lstm(model, X_train_pad, X_test_pad, y_train, y_test)

    # 8. Evaluate
    lstm_result, y_pred, y_pred_prob = evaluate_lstm(model, X_test_pad, y_test)

    # 9. Plots
    print("\n[9] Generating plots...")
    plot_training_curves(history)
    plot_confusion_matrix(y_test, y_pred)
    all_results = {**baseline_results, 'LSTM': lstm_result}
    plot_model_comparison(all_results)
    plot_sentiment_distribution(df)

    # 10. Inference
    run_inference_examples(model, tokenizer)

    # 11. Summary
    print_summary(all_results)

    # Save model
    model.save('models/sentiment_lstm.keras')
    print("\n  Model saved: models/sentiment_lstm.keras")
    print("  Tokenizer saved: models/tokenizer.pkl")
    print("\n  Done.")

if __name__ == "__main__":
    main()
