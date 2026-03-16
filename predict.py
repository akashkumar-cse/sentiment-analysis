"""
predict.py — run inference on any review text
Usage: python predict.py "Your review text here"
       python predict.py  (interactive mode)
"""

import sys
import pickle
import numpy as np
import re
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

MAX_LEN = 200

def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def load_model_and_tokenizer():
    model     = tf.keras.models.load_model('models/sentiment_lstm.keras')
    with open('models/tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

def predict(text, model, tokenizer):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    cleaned = clean_text(text)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, truncating='post', padding='post')
    prob    = model.predict(padded, verbose=0)[0][0]
    label   = "POSITIVE" if prob > 0.5 else "NEGATIVE"
    conf    = prob if prob > 0.5 else 1 - prob
    return label, float(conf), float(prob)

def main():
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer()
    print("Model loaded.\n")

    if len(sys.argv) > 1:
        # Command line mode
        review = " ".join(sys.argv[1:])
        label, conf, prob = predict(review, model, tokenizer)
        print(f"Review    : {review}")
        print(f"Sentiment : {label}")
        print(f"Confidence: {conf:.4f}")
        print(f"Raw prob  : {prob:.4f} (>0.5 = positive)")
    else:
        # Interactive mode
        print("Interactive mode — type a review and press Enter.")
        print("Type 'quit' to exit.\n")
        while True:
            review = input("Review: ").strip()
            if review.lower() in ('quit', 'exit', 'q'):
                break
            if not review:
                continue
            label, conf, prob = predict(review, model, tokenizer)
            print(f"  Sentiment : {label}")
            print(f"  Confidence: {conf:.4f}\n")

if __name__ == "__main__":
    main()
