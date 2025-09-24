from collections import Counter
import numpy as np
import pandas as pd
import math
from nltk import FreqDist
from nltk.tokenize import wordpunct_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

nltk.download('stopwords')

# --- Load corpus ---
porter = PorterStemmer()  
corpus = pd.read_csv('data/disaster-tweets.csv')["text"].to_numpy()
clean_corpus = []
stop_punc = set(stopwords.words('english')).union(set(punctuation)).union(
    {'e','n','r','h','l','c','u','p','g','f','w','b','://','//',':/','\x89','...','http','co'}
)

# --- Clean corpus ---
for doc in corpus:
    words = wordpunct_tokenize(doc)
    words = [porter.stem(w.lower()) for w in words if w.lower() not in stop_punc]
    clean_corpus.append(words)

# --- Vocabulary ---
vocab_set = set()
for doc in clean_corpus:
    vocab_set.update(doc)
vocab = list(vocab_set)

# Precompute big text only once
joined_corpus = " ".join(corpus.tolist())
vocab.sort(key=lambda x: joined_corpus.count(x)/len(joined_corpus), reverse=True)
vocab = vocab[:10000]

# --- Document counts (idf prep) ---
doc_counts = {word: 0 for word in vocab}
for doc in clean_corpus:
    unique_words = set(doc)  # avoid recounting same word in doc
    for word in unique_words:
        if word in doc_counts:
            doc_counts[word] += 1

idf_table = {word: math.log10(len(corpus)/doc_counts[word]) for word in vocab}

def occ_score(word, doc):
    return 1 if word in doc else 0

def numocc_score(word, doc):
    return Counter(doc)[word]  # faster than doc.count()

def freq_score(word, doc):
    counts = Counter(doc)
    return counts[word] / len(doc) if doc else 0

def tfidf_score(word, doc):
    return freq_score(word, doc) * idf_table[word]

# --- TF-IDF Matrix ---
X = np.zeros((len(clean_corpus), len(vocab)), dtype=np.float32)
for doc_idx, doc in enumerate(clean_corpus):
    counts = Counter(doc)
    for word, cnt in counts.items():
        if word in idf_table:  # only keep vocab words
            tf = cnt / len(doc)
            X[doc_idx][vocab.index(word)] = tf * idf_table[word]

# --- Naive Bayes ---
class MultinomialNaiveBayes:
    def __init__(self, nb_classes, nb_words, pseudocount):
        self.nb_classes = nb_classes
        self.nb_words = nb_words
        self.pseudocount = pseudocount
  
    def fit(self, X, Y):
        nb_examples = X.shape[0]
        self.priors = np.bincount(Y) / nb_examples

        occs = X.T @ np.eye(self.nb_classes)[Y]  # word counts per class
        self.like = (occs.T + self.pseudocount)
        self.like /= self.like.sum(axis=1, keepdims=True) + self.nb_words*self.pseudocount
          
    def predict(self, bow):
        probs = np.log(self.priors)
        nz = bow.nonzero()[0]  # only nonzero words
        for c in range(self.nb_classes):
            probs[c] += (bow[nz] * np.log(self.like[c, nz])).sum()
        return np.argmax(probs)
  
    def predict_multiply(self, bow):
        probs = np.copy(self.priors)
        nz = bow.nonzero()[0]
        for c in range(self.nb_classes):
            probs[c] *= np.prod(self.like[c, nz] ** bow[nz])
        return np.argmax(probs)


class_names = ['0','1']
targets = pd.read_csv('data/disaster-tweets.csv')["target"].to_numpy()

split_idx = int(len(X) * 0.8)
X_train, y_train = X[:split_idx], targets[:split_idx]
X_test, y_test = X[split_idx:], targets[split_idx:]

model = MultinomialNaiveBayes(nb_classes=2, nb_words=len(vocab), pseudocount=1)
model.fit(X_train, y_train)

# --- Prediction with log ---
hits = 0
for i, bow in enumerate(X_test):
    prediction = model.predict(bow)
    #print('Predicted class (with log):', class_names[prediction],
    #      '\nTrue class =', y_test[i])
    if int(class_names[prediction]) == y_test[i]:
        hits += 1

print("\nHit percentage", hits / len(X_test))

# --- Prediction without log ---
hits = 0
for i, bow in enumerate(X_test):
    prediction = model.predict_multiply(bow)
    #print('Predicted class (without log):', class_names[prediction],
     #     'real class =', y_test[i])
    if int(class_names[prediction]) == y_test[i]:
        hits += 1

print("\nHit percentage", hits / len(X_test))

positive = [clean_corpus[i] for i in range(len(clean_corpus)) if targets[i] == 1]
negative = [clean_corpus[i] for i in range(len(clean_corpus)) if targets[i] == 0]
pos_counter = Counter()
neg_counter = Counter()

for doc in positive:
    pos_counter.update(doc)
for doc in negative:
    neg_counter.update(doc)

def neg_score(x):
    return neg_counter.get(x, 0)

def pos_score(x):
    return pos_counter.get(x, 0)

def lr_score(x):
    pos = pos_score(x)
    neg = neg_score(x)
    if pos >= 10 and neg >= 10:
        return pos / neg
    return -1

# Top words
top_5_pos = [w for w, _ in pos_counter.most_common(5)]
top_5_neg = [w for w, _ in neg_counter.most_common(5)]

# LR scores
lr_scores = [(w, lr_score(w)) for w in vocab if lr_score(w) != -1]
lr_scores.sort(key=lambda x: x[1])

max_lr = [w for w, _ in lr_scores[-5:]]
min_lr = [w for w, _ in lr_scores[:5]]

print("5 reci sa najvecim pojavljivanjem u tvitovima sa nesrecom", top_5_pos)
print("5 reci sa najvecim pojavljivanjem u tvitovima bez nesrece", top_5_neg)
print("Maksimalni LR(rec) score", max_lr)
print("Minimalni LR(rec) score", min_lr)
