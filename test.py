import nltk
from textblob import TextBlob
from nltk.corpus import stopwords

nltk.download('stopwords')
STOP_WORDS = set(stopwords.words("english"))

for i in STOP_WORDS:
    print(i)