import re
from textblob import TextBlob
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))

POS_THRESHOLD = 0.1
NEG_THRESHOLD = -0.1


# ---------- Preprocessing ----------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()

    clean_words = []
    for w in words:
        if w not in STOP_WORDS:
            clean_words.append(w)

    return clean_words


# ---------- Tokenize ----------
def tokenize_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = text.split()
    return tokens


# ---------- Word statistics ----------
def word_statistics(words):
    freq = {}

    for w in words:
        if w in freq:
            freq[w] += 1
        else:
            freq[w] = 1

    total_words = len(words)
    unique_words = len(freq)

    return total_words, unique_words, freq


def top_10_words(freq_dict):
    items = list(freq_dict.items())
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:10]


# ---------- Sentiment ----------
def sentiment_analysis(text):
    blob = TextBlob(text)
    sentences = blob.sentences

    result = {
        "positive": [],
        "neutral": [],
        "negative": []
    }

    for s in sentences:
        polarity = s.sentiment.polarity

        if polarity > POS_THRESHOLD:
            result["positive"].append(str(s))
        elif polarity < NEG_THRESHOLD:
            result["negative"].append(str(s))
        else:
            result["neutral"].append(str(s))

    return result
