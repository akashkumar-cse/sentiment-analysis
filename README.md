# IMDB Sentiment Analysis — Bidirectional LSTM

An end-to-end deep learning pipeline that classifies IMDB movie reviews as **positive** or **negative** using a Bidirectional LSTM built with TensorFlow/Keras.

## Overview

This project trains a single, well-tuned Bidirectional LSTM on 50,000 IMDB movie reviews. It covers the full workflow: cleaning raw HTML-laden review text, tokenizing and padding sequences, training with early stopping, and evaluating with standard classification metrics and visual diagnostics.

## Dataset

**IMDB Dataset of 50K Movie Reviews** — [Kaggle link](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

- 50,000 reviews total, perfectly balanced (25,000 positive / 25,000 negative)
- Two columns: `review` (text) and `sentiment` (`positive` / `negative`)

Download the CSV and place it at `data/IMDB Dataset.csv`.

## Model Architecture

```
Embedding(vocab_size=20000, embedding_dim=128)
Bidirectional LSTM(64, return_sequences=True)
Dropout(0.4)
Bidirectional LSTM(32)
Dropout(0.4)
Dense(32, activation="relu")
Dropout(0.3)
Dense(1, activation="sigmoid")
```

- **Loss:** binary cross-entropy
- **Optimizer:** Adam (lr=1e-3)
- **Regularization:** dropout after each recurrent/dense block + early stopping on validation loss
- **Sequence length:** 200 tokens (padded/truncated)
- **Vocabulary:** top 20,000 most frequent words

The stacked bidirectional layers let the model read each review both forward and backward before making a decision, which helps it pick up on context that a single-direction LSTM would miss (e.g. sentiment-flipping words like "not" or "but" appearing late in a sentence).

## Project Structure

```
sentiment-analysis/
├── train.py              # full pipeline: preprocess, train, evaluate, plot
├── predict.py             # inference on new review text (CLI + interactive)
├── utils.py                # shared text cleaning + constants (used by both scripts)
├── requirements.txt
├── data/
│   └── IMDB Dataset.csv    # download from Kaggle (see link above)
├── models/
│   ├── sentiment_lstm.keras  # saved after training
│   └── tokenizer.pkl         # saved tokenizer
└── plots/
    ├── data_distribution.png   # class balance check
    ├── training_curves.png     # train vs val accuracy/loss
    └── confusion_matrix.png    # test set confusion matrix
```

## Setup

```bash
git clone <your-repo-url>
cd sentiment-analysis
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset from Kaggle and place it at `data/IMDB Dataset.csv`.

## Usage

**Train the model:**

```bash
python train.py
```

This will clean the data, split it into train/validation/test sets (80/10/10, stratified), train the LSTM with early stopping, and save:
- the trained model to `models/sentiment_lstm.keras`
- the fitted tokenizer to `models/tokenizer.pkl`
- diagnostic plots to `plots/`

**Run predictions:**

```bash
# single review from the command line
python predict.py "This movie was a complete waste of time."

# interactive mode
python predict.py
>> The cinematography was stunning and the story kept me hooked the whole way through.
Sentiment: POSITIVE  (confidence: 96.42%)
```

## Evaluation

The model is evaluated on a held-out test set (10% of the data, never seen during training):

| Metric | Score |
|---|---|
| Accuracy | 87.05% |
| Precision | 89.11% |
| Recall | 84.53% |
| F1-score | 86.76% |

Training stopped automatically at epoch 5 via early stopping — validation loss was lowest at epoch 2 (0.317) and didn't improve for 3 consecutive epochs after that, so the best-performing weights (epoch 2) were restored rather than using the final epoch's. Training accuracy kept climbing past 96% while validation accuracy plateaued around 85–87%, which is the expected gap on a 50K-review dataset with a model of this capacity — dropout and early stopping are what keep that gap from growing further.

Worth noting: validation accuracy actually peaked slightly later (epoch 4) than validation loss (epoch 2), even though loss was already rising by then. That's expected — loss is a continuous, confidence-sensitive signal, so it picks up on the model becoming overconfident on wrong predictions before that shows up as a drop in raw accuracy. This is why the checkpoint/early-stopping criterion here is validation loss rather than validation accuracy.

**Data distribution**

![Class distribution](plots/data_distribution.png)

**Training curves**

![Training curves](plots/training_curves.png)

**Confusion matrix**

![Confusion matrix](plots/confusion_matrix.png)

## Notes on Design Choices

- **Text cleaning lives in `utils.py`** and is imported by both `train.py` and `predict.py`, so the exact same preprocessing is guaranteed at train time and inference time.
- **Tokenizer is fit only on the training split** to avoid data leakage from validation/test reviews into the vocabulary.
- **Bidirectional LSTM over a single-direction LSTM** because review sentiment often depends on words that appear later in the sentence (negations, contrastive clauses).
- **Early stopping + dropout** to control overfitting given the relatively small (50K review) dataset size.

---

## Key Concepts

**Embedding layer**
A trainable lookup table. Each word index maps to a row of `EMBEDDING_DIM` floats. During training, backpropagation updates these floats so words used in similar contexts end up with similar vectors — "good" and "great" end up close together in embedding space, while "good" and "terrible" end up far apart.

**LSTM gates**
An LSTM cell has three gates that control what flows through its memory:
- **Forget gate** — decides what old information is no longer relevant and erases it
- **Input gate** — decides what new information from the current word is worth storing
- **Output gate** — decides what part of the memory cell to output at this step

Together these solve the vanishing-gradient problem that plain RNNs have, where influence from early words in a long sequence fades out before reaching the end.

**Bidirectional**
A regular LSTM only reads left-to-right, so it decides how it feels about a word before seeing what comes after it. Wrapping the LSTM in `Bidirectional()` runs a second LSTM right-to-left over the same sequence and concatenates both outputs, giving the model full-sentence context when it makes its decision. This matters for sentiment, where a late qualifier like "...but the ending ruined it" flips the meaning of everything before it.

**Padding**
Reviews have different lengths, but LSTM needs fixed-length input per batch. `MAX_LEN=200`: shorter reviews are zero-padded, longer ones truncated. Padding uses `padding="post"` (zeros added at the end) so real content stays at the start of the sequence.

**Early stopping**
Monitors validation loss during training. If it doesn't improve for 3 consecutive epochs, training halts and the model's best-performing weights (not the final epoch's) are restored automatically, preventing overfitting in later epochs.

**Why save the tokenizer separately from the model**
The tokenizer builds the word → integer-index vocabulary during training. If a new tokenizer were fit at inference time, "good" might map to a different index than it did during training, and the model's learned weights for that index would now correspond to the wrong word. Saving and reloading the exact same tokenizer guarantees identical mapping every time.

---

## Interview Q&A

**Explain your project in 2 minutes.**
I built a sentiment analysis system on 50,000 IMDB movie reviews using a Bidirectional LSTM. I implemented the full pipeline myself: cleaning raw HTML-laden review text, tokenizing and padding sequences to a fixed length, training an embedding + stacked BiLSTM architecture with dropout and early stopping, and evaluating with precision/recall/F1 and a confusion matrix on a held-out test set. The tokenizer and trained weights are both persisted so inference reproduces training-time behavior exactly.

**Why LSTM for this task?**
Text is sequential — meaning depends on word order, and a word's contribution to sentiment can depend on what came before it ("not good" vs "good"). Plain RNNs struggle with this over longer sequences because of vanishing gradients. LSTM solves this with gated memory: the forget gate erases irrelevant information, the input gate stores new relevant information, and the output gate controls what's emitted at each step.

**What are the three LSTM gates?**
Forget gate erases information from memory that's no longer relevant. Input gate decides what new information from the current word is worth storing. Output gate decides what part of the memory cell gets exposed as the layer's output at this timestep.

**Why did you use a Bidirectional LSTM instead of a regular one?**
A regular LSTM only has context from words before the current position. Sentiment-flipping words often come later in a sentence ("the acting was great, but the plot was a mess") — a forward-only LSTM has already partially formed an opinion before seeing the flip. Bidirectional reads the sequence both forward and backward and combines both, so every position has full-sentence context.

**Why do you pad sequences?**
LSTM processes batches of sequences, and all sequences in a batch must be the same length as a tensor. Reviews vary from a few words to several hundred, so I fixed `MAX_LEN=200`: shorter reviews get zero-padded, longer ones truncated. Padding at the end (`post`) keeps real content at the front of the sequence.

**What is overfitting, and how did you handle it?**
Overfitting is when the model memorizes training data rather than learning generalizable patterns — training accuracy keeps climbing while validation accuracy plateaus or worsens. I handled it with dropout layers (randomly disabling neurons during training) and early stopping (halting when validation loss stops improving and restoring the best-performing weights).

**What is the embedding layer doing?**
It's a trainable lookup table mapping each word's integer index to a dense vector of floats. Backpropagation adjusts these vectors during training so that words used in similar contexts converge to similar vectors — the model effectively learns word meaning as a byproduct of learning sentiment.

**Why save the model and tokenizer separately?**
The tokenizer's word-to-index mapping has to be identical at inference time to what the model was trained on. If a fresh tokenizer were fit on new text at prediction time, the same word could get a different index than during training, and the model's learned weights for that index would correspond to the wrong word — producing meaningless predictions. Saving and reloading the exact fitted tokenizer avoids that.

---

## Resume Bullet Point

> Built an end-to-end sentiment analysis system on 50,000 IMDB movie reviews using a Bidirectional LSTM in TensorFlow/Keras. Implemented the full NLP pipeline — HTML/text cleaning, tokenization, sequence padding, and trainable word embeddings — with dropout regularization and early stopping to control overfitting. Evaluated with precision, recall, F1-score, and confusion matrix on a held-out test set; persisted model and tokenizer artifacts to guarantee reproducible inference.

## License

MIT