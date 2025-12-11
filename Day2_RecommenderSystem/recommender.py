# Day 2: Movie Recommender System
# Objective: Implement a user-based collaborative filtering recommender system.


# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns


# Step 2: Create or load user-item rating matrix
ratings_data = {
    'Alice': {
        'The Matrix': 5, 'Inception': 4, 'Titanic': 3, 'Interstellar': np.nan,
        'Frozen': np.nan, 'The Dark Knight': 5, 'Toy Story': 3
    },
    'Bob': {
        'The Matrix': 4, 'Inception': 5, 'Titanic': np.nan, 'Interstellar': 5,
        'Frozen': 2, 'The Dark Knight': 4, 'Toy Story': np.nan
    },
    'Charlie': {
        'The Matrix': 5, 'Inception': 3, 'Titanic': 2, 'Interstellar': 4,
        'Frozen': 1, 'The Dark Knight': np.nan, 'Toy Story': 4
    },
    'David': {
        'The Matrix': 2, 'Inception': np.nan, 'Titanic': 4, 'Interstellar': 3,
        'Frozen': 5, 'The Dark Knight': 3, 'Toy Story': 5
    },
    'Eve': {
        'The Matrix': 3, 'Inception': 5, 'Titanic': 4, 'Interstellar': 5,
        'Frozen': np.nan, 'The Dark Knight': 5, 'Toy Story': 4
    },
    'Frank': {
        'The Matrix': 4, 'Inception': np.nan, 'Titanic': 5, 'Interstellar': 4,
        'Frozen': 2, 'The Dark Knight': 3, 'Toy Story': np.nan
    }
}

rating_df = pd.DataFrame(ratings_data).T
print("Original ratings:")
print(rating_df)


# Step 3: Fill missing values (e.g., with 0 or average)
filled_ratings = rating_df.fillna(0)
print("\nFilled ratings (NaN replaced with 0):")
print(filled_ratings)


# Step 4: Compute user-user similarity (cosine similarity)
user_sim = pd.DataFrame(
    cosine_similarity(filled_ratings),
    index=filled_ratings.index,
    columns=filled_ratings.index
)

plt.figure(figsize=(6, 4))
sns.heatmap(user_sim, annot=True, cmap="YlGnBu")
plt.title("User Similarity (Cosine)")
plt.show()


# Step 5: Predict ratings using similar users
def predict_user_based(target_user, target_item):
    # If rating already exists, return it
    if not np.isnan(rating_df.loc[target_user, target_item]):
        return rating_df.loc[target_user, target_item]
    
    sims = []
    weighted = []
    for other_user in rating_df.index:
        if other_user == target_user:
            continue
        # Use only users who rated the target item
        if not np.isnan(rating_df.loc[other_user, target_item]):
            sim = user_sim.loc[target_user, other_user]
            rating = rating_df.loc[other_user, target_item]
            sims.append(sim)
            weighted.append(sim * rating)
    
    # Compute weighted average of ratings
    if sims:
        return round(sum(weighted) / sum(sims), 2)
    return np.nan


# Example prediction
user_pred = predict_user_based("Alice", "Interstellar")
print(f"\n[User-based] Alice - 'Interstellar' predicted rating: {user_pred}")


# Step 6: Recommend top-N items
def recommend_items(user, n=3):
    preds = {}
    for item in rating_df.columns:
        if np.isnan(rating_df.loc[user, item]):
            preds[item] = predict_user_based(user, item)
    sorted_preds = sorted(preds.items(), key=lambda x: x[1] if x[1] is not None else 0, reverse=True)
    return sorted_preds[:n]

recommendations = recommend_items("Alice", n=3)
print(f"\nTop recommendations for Alice:")
for movie, score in recommendations:
    print(f"{movie}: {score}")


# Step 7: (Optional) Visualize similarity or recommendations
plt.figure(figsize=(6, 4))
sns.barplot(x=[m for m, _ in recommendations], y=[s for _, s in recommendations], palette="viridis")
plt.title("Top Recommended Movies for Alice")
plt.xlabel("Movie")
plt.ylabel("Predicted Rating")
plt.show()
