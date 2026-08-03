"""
predict.py
Run inference with the trained LSTM sentiment model.

Usage:
    python predict.py "This movie was absolutely fantastic, I loved it!"

    # or interactive mode (no argument):
    python predict.py
"""

import sys
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils import clean_text, MAX_LEN, MODEL_PATH, TOKENIZER_PATH


def load_artifacts():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_sentiment(text: str, model, tokenizer) -> dict:
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

    prob_positive = float(model.predict(padded, verbose=0)[0][0])
    label = "positive" if prob_positive >= 0.5 else "negative"
    confidence = prob_positive if label == "positive" else 1 - prob_positive

    return {
        "text": text,
        "sentiment": label,
        "confidence": round(confidence, 4),
        "raw_score": round(prob_positive, 4),
    }


def main():
    model, tokenizer = load_artifacts()

    if len(sys.argv) > 1:
        review = " ".join(sys.argv[1:])
        result = predict_sentiment(review, model, tokenizer)
        print(f"\nReview   : {result['text']}")
        print(f"Sentiment: {result['sentiment'].upper()}  (confidence: {result['confidence']:.2%})")
        return

    print("Interactive mode - type a review and press Enter (Ctrl+C to quit).\n")
    try:
        while True:
            review = input(">> ")
            if not review.strip():
                continue
            result = predict_sentiment(review, model, tokenizer)
            print(f"Sentiment: {result['sentiment'].upper()}  (confidence: {result['confidence']:.2%})\n")
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
