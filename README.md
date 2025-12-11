# 🤖 AI Workshop

A collection of hands-on mini-projects designed to build strong foundations in Artificial Intelligence and Machine Learning — one day at a time.  
Each project focuses on a key concept, from classical ML models to modern semantic embeddings.

---

## 📘 Overview

| Day       | Project                                   | Description                                                                                   |
| --------- | ----------------------------------------- | --------------------------------------------------------------------------------------------- |
| **Day 1** | 🧮 MNIST Image Classifier                 | Train a Random Forest classifier on handwritten digits (MNIST dataset) and visualize results. |
| **Day 2** | 🎬 Movie Recommender System               | Implement a user-based collaborative filtering recommender using cosine similarity.           |
| **Day 3** | 🧠 Semantic Search with TF-IDF and MiniLM | Compare keyword-based and semantic search using TF-IDF and MiniLM sentence embeddings.        |

## 🚀 Getting Started

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/HasanAbdullozoda3663/ai_workshop.git
cd ai_workshop
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # On Mac/Linux
venv\Scripts\activate      # On Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

## 🧩 Project Details

#### 🗓️ Day 1: MNIST Image Classifier

Goal: Train a simple Random Forest classifier on the MNIST dataset.

- Loads and normalizes 70,000 handwritten digit images.

- Visualizes flattened vs. 2D images.

- Splits dataset into train/test.

- Evaluates accuracy and displays sample predictions.

Libraries: scikit-learn, matplotlib, numpy

#### 🗓️ Day 2: Movie Recommender System

Goal: Build a user-based collaborative filtering system.

- Uses a small custom dataset of users and movie ratings.

- Computes user–user cosine similarity.

- Predicts missing ratings using weighted averages.

- Recommends top-N movies per user.

- Visualizes user similarity and recommendation results.

Libraries: pandas, numpy, scikit-learn, seaborn, matplotlib

#### 🗓️ Day 3: Semantic Search with TF-IDF and MiniLM

Goal: Compare keyword vs. semantic similarity search.

- Loads a subset of the SQuAD dataset using datasets.

- Performs TF-IDF vectorization and cosine similarity search.

- Uses sentence-transformers/all-MiniLM-L6-v2 for semantic embeddings.

- Visualizes embeddings via t-SNE.

- Implements FAISS for high-speed vector search.

Libraries:
scikit-learn, sentence-transformers, datasets, matplotlib, faiss, numpy

```
📦 Example Directory Structure

ai_workshop/
│
├── Day1_MNIST_Classifier/
│   └── mnist_classifier.py
│
├── Day2_Movie_Recommender/
│   └── movie_recommender.py
│
├── Day3_Semantic_Search/
│   └── semantic_search.py
│
├── requirements.txt
└── README.md
```

#### 🧰 Requirements

Library Purpose
| Library | Purpose |
| ----------------------- | --------------------------- |
| `scikit-learn` | ML models and metrics |
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Visualization |
| `sentence-transformers` | MiniLM embeddings |
| `datasets` | Load sample NLP datasets |
| `faiss` | Efficient similarity search |

You can install all dependencies with:

```
pip install -r requirements.txt
```

#### 📊 Visualization Examples

MNIST Sample:

User Similarity Heatmap:

t-SNE Embedding Visualization:

#### 🎯 Learning Goals

- Understand data preprocessing and normalization

- Train and evaluate ML models

- Build recommender systems using collaborative filtering

- Explore NLP vectorization and semantic embeddings

- Visualize and compare feature spaces

## 🧑‍💻 Author
**Abdullozoda Hasan Sadullo**  
📚 Student of Computer Science, Tajik Technical University  
🌐 Passionate about AI, data science, and software development.

## 🪄 License
This project is licensed under the [MIT License](LICENSE).
