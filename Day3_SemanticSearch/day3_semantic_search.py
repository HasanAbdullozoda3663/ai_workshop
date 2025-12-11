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

# Step 2: Load the DBpedia abstracts dataset

dataset = load_dataset("squad", split="train[:2000]")
corpus = [item["context"] for item in dataset]
questions = [item["question"] for item in dataset]
answers = [item["answers"]["text"][0] if item["answers"]["text"] else "" for item in dataset]
topics = [item["title"] for item in dataset]

unique_pairs = list(set(zip(corpus, topics)))
corpus, topics = zip(*unique_pairs)
corpus = list(corpus)
topics = list(topics)
# print(len(corpus))
# print(len(topics))
# print(dataset[1])


# Step 3: Define a sample search query

sample_queries = [
    "What nationality was Frédéric Chopin?",
    "What is the capital city of the state of Montana?",
    "What landmark stands in front of the Main Building at the University of Notre Dame?",
    "What term describes the deliberate killing of a large group of people, especially those of a particular ethnic group or nation?",
    "Who did Beyoncé donate the money to after performing for Gaddafi's family?"
]

# Part A: TF-IDF-based Search
## Step A1: Vectorize text using TF-IDF
## Step A2: Compute cosine similarity with the query
## Step A3: Retrieve top matching documents

tfv = TfidfVectorizer(max_features=10000, stop_words='english')
doc_vectors = tfv.fit_transform(corpus)

def search_tfidf(query, top_k=3):
    query_vector = tfv.transform([query])
    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    top_n = similarities.argsort()[-top_k:][::-1]
    for idx in top_n:
        print(f"[Score: {similarities[idx]:4f}]")
        print(corpus[idx][:300], "\n")

for query in sample_queries:
    print(f"Query: {query}")
    search_tfidf(query)

# Part B: MiniLM-based Semantic Search
## Step B1: Encode documents and query using MiniLM
## Step B2: Compute cosine similarity
## Step B3: Retrieve top matching documents


# Part C: (Optional) Visualize embeddings using t-SNE


# Part D: (Optional) Use FAISS for fast search

