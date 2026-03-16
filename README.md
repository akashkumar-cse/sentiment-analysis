# Sentiment Analysis — IMDB Movie Reviews

Compares three models on 50,000 IMDB reviews:
- Naive Bayes (baseline)
- Logistic Regression (baseline)
- Bidirectional LSTM (deep learning)

---

## Project Structure

```
sentiment-analysis/
├── train.py           ← full pipeline: preprocess, train, evaluate, plots
├── predict.py         ← inference on new review text
├── requirements.txt
├── data/
│   └── IMDB Dataset.csv    ← download from Kaggle (link below)
├── models/
│   ├── sentiment_lstm.keras ← saved after training
│   └── tokenizer.pkl        ← saved tokenizer
└── plots/
    ├── training_curves.png  ← train vs val accuracy/loss
    ├── confusion_matrix.png ← LSTM predictions
    ├── model_comparison.png ← all 3 models side by side
    └── data_distribution.png
```

---

## Dataset

**IMDB Movie Reviews — 50,000 reviews**
Download: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

- 25,000 positive, 25,000 negative (perfectly balanced)
- Place as: `data/IMDB Dataset.csv`

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Train all models (takes 10-15 mins on CPU, 3-5 mins on GPU)
python train.py

# Predict on new review
python predict.py "This movie was absolutely brilliant!"

# Interactive mode
python predict.py
```

---

## Architecture

### Text Preprocessing Pipeline
```
Raw review
  → Remove HTML tags (<br />)
  → Remove special characters, numbers
  → Lowercase
  → Tokenize (word → integer index)
  → Pad/truncate to MAX_LEN=200
```

### LSTM Architecture
```
Input (200,)
  → Embedding(10000, 128)       # word → 128-dim vector
  → SpatialDropout1D(0.2)       # regularization
  → Bidirectional(LSTM(64))     # forward + backward pass
  → Dropout(0.3)
  → Dense(32, relu)
  → Dropout(0.2)
  → Dense(1, sigmoid)           # 0=negative, 1=positive
```

### Why Bidirectional LSTM?
A regular LSTM reads text left to right. "not good" vs "good" —
the word "not" only makes sense if the model sees what follows it.
Bidirectional LSTM reads both forward and backward, capturing
context from both directions.

---

## Results (approximate)

| Model | Accuracy | F1 Score |
|---|---|---|
| Naive Bayes | ~85% | ~0.85 |
| Logistic Regression | ~89% | ~0.89 |
| BiLSTM | ~91% | ~0.91 |

LSTM outperforms classical ML because it captures word order and
context. "not good" ≠ "good" for LSTM. For TF-IDF models these
have the same bag-of-words representation.

---

## Key Concepts

### Embedding Layer
Converts each word index to a dense vector of floats.
Words with similar meanings end up with similar vectors.
"good" and "great" are close in embedding space.

### LSTM (Long Short-Term Memory)
Solves the vanishing gradient problem of vanilla RNNs.
Uses three gates — forget, input, output — to control
what information to keep or discard over long sequences.

### Padding
Reviews have different lengths. LSTM needs fixed-length input.
Short reviews are zero-padded to MAX_LEN=200.
Long reviews are truncated at 200 words.

### Early Stopping
Monitors validation loss. Stops training if it does not
improve for 3 consecutive epochs. Prevents overfitting.
Restores best weights automatically.

---

## Interview Q&A

**Q: Why did you use BiLSTM and not a regular LSTM?**
A: BiLSTM reads the sequence in both directions. In sentiment
analysis context matters bidirectionally — "not good" needs the
model to connect "not" with "good". Regular LSTM only sees past
context. BiLSTM sees both past and future context for each word.

**Q: Why do you pad sequences?**
A: LSTM processes sequences in batches. All sequences in a batch
must have the same length. I pad shorter reviews with zeros and
truncate longer ones at 200 words — which covers 95%+ of reviews
without excessive padding.

**Q: Why does LSTM beat Logistic Regression here?**
A: Logistic Regression with TF-IDF treats text as a bag of words —
word order is lost. "not good" and "good not" are identical to it.
LSTM is sequence-aware — it processes words in order and carries
context through its hidden state, so word order matters.

**Q: What is the Embedding layer doing?**
A: It maps each word index (an integer) to a dense vector of 128
floats. These vectors are learned during training. Words that
appear in similar contexts end up with similar vector
representations. It is a trainable lookup table.

**Q: How did you prevent overfitting?**
A: Three ways. First, Dropout and SpatialDropout1D randomly drop
neurons during training, forcing the model to learn redundant
representations. Second, EarlyStopping halts training when
validation loss stops improving. Third, the dataset is large
enough (40,000 training samples) to reduce overfitting risk.

**Q: What is the difference between precision and recall?**
A: Precision = of all reviews predicted positive, how many were
actually positive. Recall = of all actually positive reviews,
how many did we correctly identify. F1 is the harmonic mean of
both. For balanced datasets like IMDB, accuracy is sufficient,
but reporting all three shows you understand evaluation properly.

**Q: Why Bidirectional and not just stacking two LSTM layers?**
A: Stacked LSTMs add depth — each layer learns higher-level
features. Bidirectional adds directionality — same layer
processes forward and backward. For sentiment analysis,
directionality helps more than depth because the key signal
is often the relationship between nearby words.

---

## Resume Bullet Points

> Built a sentiment analysis system on 50,000 IMDB reviews comparing
> Naive Bayes, Logistic Regression, and Bidirectional LSTM.
> Implemented full NLP pipeline: HTML cleaning, tokenization, padding,
> embedding. BiLSTM achieved ~91% accuracy, outperforming TF-IDF
> baselines by 6%. Includes training curves, confusion matrix,
> and model comparison visualizations.
