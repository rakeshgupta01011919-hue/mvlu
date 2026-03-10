from collections import defaultdict
import re 

# sample documents 
docs = {
    "D1": "I love data science",
    "D2": "Data science is powerful",
    "D3": "I love machine learning"
}
index = defaultdict(set)  # inverted index
for doc_id, text in docs.items():
    words = re.findall(r'\w+', text.lower())  # tokenize and lowercase 
    for word in words:
        index[word].add(doc_id)
print("Inverted Index:")
for word, doc_ids in index.items():
    print(f"{word}: {doc_ids}")

query = "science"
result = index.get(query.lower(),[])
print("Query", query)
print("Documents Found: ", result) 


def boolean_search(term1,term2,op): # 2 tfidf cosine similarity 
    set1 = set(index.get(term1, []))
    set2 = set(index.get(term2, []))
    if op == "AND":
        return set1 & set2
    elif op == "OR":
        return set1 | set2
    elif op == "NOT":
        return set1 - set2
print("result:",boolean_search("data","science","AND"))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
documents = [
    "I love data science",
    "Data science is powerful",
    "Machine learning and AI"
]
query = ["data science"]
vectorizer = TfidfVectorizer() # create tfidf matrix
doc_matrix = vectorizer.fit_transform(documents)
query_vec = vectorizer.transform(query)
similarity = cosine_similarity(query_vec, doc_matrix) # cosine similarity
print("Similarity Scores:", similarity)

import Levenstein #3 edit distance for spell correction
words = ["data", "science", "machine", "learning"]
query = "scince"
correct =min(words, key=lambda w: Levenstein.distance(w, query)) # spell correction
print("Original", query)
print("Corrected", correct)

query = "scince"
correct_word = min(index.keys(), key=lambda w: Levenshtein.distance(query, w)) # spelling correction
print("Did you mean:", correct_word)
docs_found = index.get(correct_word, []) # retrieval
print("Documents:", docs_found)

from sklearn.metrics import average_precision_score # 4 precision
y_true = [1,1,0,1,0] # relevance of documents
y_scores = [0.9,0.8,0.4,0.7,0.2] # predicted scores
ap = average_precision_score(y_true, y_scores)
print("Average Precision:", ap)

from sklearn.feature_extraction.text import TfidfVectorizer  # 5 tfidf and naive bayes classification
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
texts = [ "AI and machine learning",
    "Stock market investment",
    "Football world cup",
    "Deep learning tutorial",
    "Share market analysis"]
labels = ["Tech","Finance","Sports","Tech","Finance"]
model = Pipeline([   # pipeline
    ("tfidf", TfidfVectorizer()),
    ("clf", MultinomialNB())  ])

model.fit(texts, labels)
test = ["machine learning course"]
prediction = model.predict(test)
print("Predicted Category:", prediction[0])
from sklearn.metrics import accuracy_score
pred = model.predict(texts)
acc = accuracy_score(labels, pred)
print("Accuracy:", acc)

from sklearn.feature_extraction.text import TfidfVectorizer # 6 clustering with k-means
from sklearn.cluster import KMeans
docs = ["machine learning tutorial",
    "deep learning neural network",
    "stock market trading",
    "investment and finance"]
vectorizer = TfidfVectorizer() # text to vectors
X = vectorizer.fit_transform(docs)
kmeans = KMeans(n_clusters=2, random_state=0)  # clustering
kmeans.fit(X)
print("Cluster Labels:", kmeans.labels_)
from sklearn.metrics import silhouette_score
score = silhouette_score(X, kmeans.labels_)
print("Silhouette Score:", score)

import requests # 7  web crawling and parsing
from bs4 import BeautifulSoup
url = "https://example.com"
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser") # parse HTML
print("Page Title:", soup.title.text)
print("\nLinks found:")
for link in soup.find_all("a"): # extract links
    href = link.get("href")
    print(href)
import urllib.robotparser
rp = urllib.robotparser.RobotFileParser()
rp.set_url("https://example.com/robots.txt")
rp.read()
print(rp.can_fetch("*", "https://example.com"))

import networkx as nx  # 8 PageRank algorithm
G = nx.DiGraph() # create web graph
G.add_edges_from([("A","B"),
    ("A","C"),
    ("B","C"),
    ("C","A")])
pr = nx.pagerank(G) # calculate PageRank
print("PageRank Scores:")
for page, score in pr.items():
    print(page, round(score,3))

import numpy as np # 9 learning to rank with logistic regression
from sklearn.linear_model import LogisticRegression
X = np.array([ # features of documents
    [0.9,0.7],  # doc1
    [0.4,0.5],  # doc2
    [0.8,0.6]  ]) # doc3 
y = [3,1,2] # relevance labels
model = LogisticRegression() # train model
model.fit(X,y)
scores = model.predict_proba(X) # predict ranking score
print("Ranking Scores:")
print(scores)

from sumy.summarizers.lsa import LsaSummarizer # 10 q&a  summary 
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
text = """Artificial intelligence is transforming industries.
Machine learning improves automation.
Companies use AI for decision making."""
parser = PlaintextParser.from_string(text, Tokenizer("english"))
summarizer = LsaSummarizer()
summary = summarizer(parser.document, 2)
print("Summary:")
for sentence in summary:
    print(sentence)
from transformers import pipeline
qa = pipeline("question-answering")
context = "Python is a programming language created by Guido van Rossum."
question = "Who created Python?"
result = qa(question=question, context=context)
print("Answer:", result["answer"])