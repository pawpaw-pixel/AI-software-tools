Task 1: Classical ML with Scikit-learn
# Task 1: Decision Tree Classifier on Iris Dataset

# Step 1: Import libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

# Step 2: Load dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

# Step 3: Handle missing values (none in this dataset, but let's demonstrate)
X.fillna(X.mean(), inplace=True)

# Step 4: Encode labels (already numeric, but for demonstration)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

# Step 6: Train Decision Tree
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Step 7: Predict and evaluate
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print(f"Accuracy: {accuracy:.3f}")

Task 2: Deep Learning with TensorFlow (CNN on MNIST)
# Task 2: CNN on MNIST Dataset

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Step 2: Preprocess data
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

# Step 3: Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Step 4: Compile model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 5: Train model
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# Step 6: Evaluate model
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.3f}")

# Step 7: Visualize predictions on 5 random images
predictions = model.predict(x_test[:5])
plt.figure(figsize=(10, 2))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Pred: {np.argmax(predictions[i])}\nTrue: {y_test[i]}")
    plt.axis('off')
plt.show()

Task 3: NLP with spaCy (NER + Sentiment)
# Task 3: NLP with spaCy
import spacy

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Sample Amazon reviews
reviews = [
    "I love my new Samsung Galaxy phone! The camera is amazing.",
    "This Apple charger stopped working after one week. Terrible quality.",
    "The Sony headphones have excellent sound and comfort."
]

for review in reviews:
    doc = nlp(review)
    print(f"\nReview: {review}")
    
    # Extract entities
    for ent in doc.ents:
        print(f"Entity: {ent.text} | Label: {ent.label_}")
    
    # Simple rule-based sentiment (positive/negative)
    positive_words = ["love", "excellent", "amazing", "great"]
    negative_words = ["terrible", "bad", "poor", "stopped"]
    
    score = sum(1 for w in doc if w.lemma_.lower() in positive_words) - \
            sum(1 for w in doc if w.lemma_.lower() in negative_words)
    
    sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    print("Sentiment:", sentiment)


print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
