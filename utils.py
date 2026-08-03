"""
utils.py
Shared constants and text-cleaning logic used by both train.py and predict.py.
Keeping this in one place guarantees train-time and inference-time preprocessing
never drift apart.
"""

import re
import string

# ---------------------------------------------------------------------------
# Constants (must stay identical between training and inference)
# ---------------------------------------------------------------------------
VOCAB_SIZE = 20000       # number of most-frequent words kept in the tokenizer
MAX_LEN = 200            # sequence length reviews are padded / truncated to
EMBEDDING_DIM = 128       # size of the learned word embedding vectors
OOV_TOKEN = "<OOV>"      # token used for out-of-vocabulary words

MODEL_PATH = "models/sentiment_lstm.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"

_HTML_TAG_RE = re.compile(r"<.*?>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    Normalize a raw review into clean lowercase text.
    Steps: strip HTML tags (IMDB reviews contain '<br />'), strip URLs,
    lowercase, remove punctuation/digits, collapse whitespace.
    """
    text = str(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text
