# Day 3: Semantic Search with TF-IDF and MiniLM
# Objective: Compare keyword-based and embedding-based semantic search.


# Step 1: Import necessary libraries
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import faiss


# Step 2: Load the DBpedia (SQuAD) abstracts dataset
dataset = load_dataset("squad", split="train[:2000]")
corpus = [item["context"] for item in dataset]
questions = [item["question"] for item in dataset]
answers = [item["answers"]["text"][0] if item["answers"]["text"] else "" for item in dataset]
topics = [item["title"] for item in dataset]

# Remove duplicates based on (context, topic)
unique_pairs = list(set(zip(corpus, topics)))
corpus, topics = zip(*unique_pairs)
corpus = list(corpus)
topics = list(topics)
print(f"Loaded {len(corpus)} unique documents.")


# Step 3: Define a sample search query
sample_queries = [
    "What nationality was Frédéric Chopin?",
    "What is the capital city of the state of Montana?",
    "What landmark stands in front of the Main Building at the University of Notre Dame?",
    "What term describes the deliberate killing of a large group of people, especially those of a particular ethnic group or nation?",
    "Who did Beyoncé donate the money to after performing for Gaddafi's family?"
]


# ================================
# Part A: TF-IDF-based Search
# ================================

## Step A1: Vectorize text using TF-IDF
tfv = TfidfVectorizer(max_features=10000, stop_words='english')
doc_vectors = tfv.fit_transform(corpus)

## Step A2 & A3: Compute cosine similarity with query and retrieve top matches
def search_tfidf(query, top_k=3):
    query_vector = tfv.transform([query])
    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    top_n = similarities.argsort()[-top_k:][::-1]
    print(f"\n🔍 Query: {query}")
    for idx in top_n:
        print(f"[Score: {similarities[idx]:.4f}]")
        print(corpus[idx][:300], "\n")

for query in sample_queries:
    search_tfidf(query)


# ================================
# Part B: MiniLM-based Semantic Search
# ================================

## Step B1: Encode documents and queries using MiniLM
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
doc_embeddings = model.encode(corpus, convert_to_numpy=True, show_progress_bar=True)

## Step B2 & B3: Compute cosine similarity and retrieve top matching documents
def search_minilm(query, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    similarities = cosine_similarity(query_embedding, doc_embeddings).flatten()
    top_n = similarities.argsort()[-top_k:][::-1]
    print(f"\n🧠 [MiniLM Semantic Search] Query: {query}")
    for idx in top_n:
        print(f"[Score: {similarities[idx]:.4f}]")
        print(corpus[idx][:300], "\n")

for query in sample_queries:
    search_minilm(query)


# ================================
# Part C: (Optional) Visualize embeddings using t-SNE
# ================================

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
emb_2d = tsne.fit_transform(doc_embeddings[:200])  # visualize a subset

plt.figure(figsize=(8, 6))
plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c='blue', s=10, alpha=0.6)
plt.title("t-SNE Visualization of Document Embeddings (MiniLM)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.show()


# ================================
# Part D: (Optional) Use FAISS for fast search
# ================================

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

def faiss_search(query, top_k=3):
    query_emb = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_emb, top_k)
    print(f"\n⚡ [FAISS Search] Query: {query}")
    for i, idx in enumerate(indices[0]):
        print(f"[Rank {i+1}] Distance: {distances[0][i]:.4f}")
        print(corpus[idx][:300], "\n")

for query in sample_queries[:2]:
    faiss_search(query)
