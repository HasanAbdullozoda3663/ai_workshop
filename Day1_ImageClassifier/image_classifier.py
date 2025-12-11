# Day 1: MNIST Image Classifier
# Objective: Train a Random Forest classifier on the MNIST dataset.

# Step 1: Import necessary libraries
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import time


# Step 2: Load the MNIST dataset
data = fetch_openml('mnist_784', version=1)
x = data.data.to_numpy() / 255.0   # Normalize pixel values to [0, 1]
y = data.target.astype('int').to_numpy()
print(len(x), "samples loaded.")


# Step 3: Visualize a sample image
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].imshow(x[0].reshape(28, 28), cmap='gray')
ax[0].set_title("Original Image (28x28)")
ax[0].axis('off')

ax[1].plot(x[0])
ax[1].set_title("Flattened Vector (784 values)")
ax[1].set_xlabel("Pixel Index")
ax[1].set_ylabel("Pixel Intensity")

plt.tight_layout()
plt.show()


# Step 4: Split dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


# Step 5: Train a Random Forest classifier
start = time.time()
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(x_train, y_train)
end = time.time()
print(f"Training time: {end - start:.2f} seconds")


# Step 6: Evaluate model performance
y_pred = clf.predict(x_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))


# Step 7: Visualize some predictions
plt.figure(figsize=(10, 5))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Pred: {y_pred[i]}\nTrue: {y_test[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()
