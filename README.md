# Sentiment Analysis — IMDB Movie Reviews

Compares three models on 50,000 IMDB reviews:
- Naive Bayes (baseline)
- Logistic Regression (baseline)
- LSTM (deep learning)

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

# Train all models (takes 15-25 mins on CPU)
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
  → LSTM(64, dropout=0.2)       # sequential processing with memory
  → Dropout(0.3)
  → Dense(32, relu)
  → Dropout(0.2)
  → Dense(1, sigmoid)           # 0=negative, 1=positive
```

### Why LSTM?
LSTM is designed for sequential data. Text has order — the meaning of a word
depends on what came before it. Regular RNNs forget early words due to
vanishing gradients. LSTM solves this with three gates — forget, input, output —
that control what information to keep or discard across long sequences.

---

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Naive Bayes | ~87% | ~0.87 |
| Logistic Regression | ~90% | ~0.90 |
| LSTM | ~88% | ~0.88 |

Logistic Regression outperformed LSTM on this dataset because IMDB reviews
are well-structured with clear sentiment keywords — TF-IDF with bigrams
captures enough signal. This shows deep learning does not always win over
classical ML. The right model depends on the data.

---

## Key Concepts

### Embedding Layer
Converts each word index to a dense vector of floats.
Words with similar meanings end up with similar vectors.
"good" and "great" are close in embedding space.

### LSTM Gates
- Forget gate — decides what old information to erase from memory
- Input gate — decides what new information to store
- Output gate — decides what to output from memory cell

### Padding
Reviews have different lengths. LSTM needs fixed-length input.
Short reviews are zero-padded to MAX_LEN=200.
Long reviews are truncated at 200 words.

### Early Stopping
Monitors validation loss. Stops training if it does not
improve for 3 consecutive epochs. Prevents overfitting.
Restores best weights automatically.

### Why Save Tokenizer?
The tokenizer builds vocabulary mapping words to integer indices during training.
Loading the same tokenizer during inference guarantees identical word-to-index
mapping. Without it, predictions would be completely wrong.

---

## Interview Q&A

**Q: Explain your project in 2 minutes.**
A: I built a sentiment analysis system on 50,000 IMDB movie reviews comparing
three models. Naive Bayes baseline at 87%, Logistic Regression at 90%, and LSTM
at 88%. I implemented the full NLP pipeline — HTML cleaning, tokenization,
padding, embedding. Interestingly Logistic Regression beat LSTM here because
IMDB reviews have clear sentiment keywords that TF-IDF captures well. This
showed me deep learning does not always win over classical ML.

**Q: Why did you use LSTM for this task?**
A: LSTM is designed for sequential data. Text has order — "not good" is very
different from "good". Regular RNNs forget early words due to vanishing
gradients. LSTM solves this with gated memory — forget gate erases irrelevant
info, input gate stores new info, output gate controls what to emit. This
makes it suitable for sentiment where context across the full review matters.

**Q: What are the three LSTM gates?**
A: Forget gate decides what old information is no longer relevant and erases it.
Input gate decides what new information from the current word is worth storing.
Output gate decides what part of the memory cell to output at this step.
Together they solve the vanishing gradient problem of regular RNNs.

**Q: Why do you pad sequences?**
A: LSTM processes sequences in batches. All sequences in a batch must have the
same length. Reviews have different lengths — some are 50 words, some are 500.
I set MAX_LEN to 200. Shorter reviews get zeros appended, longer ones are
truncated. Zeros map to zero embeddings which contribute nothing to the output.

**Q: What is overfitting and how did you handle it?**
A: Overfitting is when the model memorizes training data instead of learning
general patterns — training accuracy keeps rising but validation accuracy stops
improving. I handled it with Dropout layers that randomly disable neurons during
training, and EarlyStopping that halts training when validation loss stops
improving for 3 epochs and restores the best weights.

**Q: Why does Logistic Regression beat LSTM here?**
A: Logistic Regression with TF-IDF and bigrams captures sentiment keywords well
on IMDB because reviews are long and well-written with clear positive and
negative words. LSTM would show its advantage more on shorter or noisier text
where word order and context matter more than keyword frequency.

**Q: What is the Embedding layer doing?**
A: It is a trainable lookup table. Each word index maps to a row of 128 floats.
During training backpropagation updates these floats so similar words end up
with similar vectors. "good" and "great" become close in embedding space while
"good" and "terrible" become far apart.

**Q: Why save both model and tokenizer separately?**
A: The tokenizer maps words to integer indices. If I retokenize during inference
without the same vocabulary, "good" might map to index 45 during training but
200 during inference. The model learned index 45 means positive — feeding 200
gives wrong predictions. Saving and loading the same tokenizer guarantees
identical mapping every time.

---

## Resume Bullet Points

> Built a sentiment analysis system on 50,000 IMDB reviews comparing Naive Bayes,
> Logistic Regression, and LSTM models. Implemented complete NLP pipeline: HTML
> cleaning, tokenization, sequence padding, and word embeddings. Includes
> training/validation curves, confusion matrix, and model comparison visualization.
> Discovered Logistic Regression outperformed LSTM — demonstrating that model
> complexity does not always guarantee better results.