"""
Training Script for Iris Naive Bayes Classifier
Trains the model on training data and evaluates on test data.
"""

import pandas as pd
import numpy as np
from data_loader import IrisDataLoader
from naive_bayes import GaussianNaiveBayes


def main():
    """Main training function."""
    print("=" * 60)
    print("IRIS CLASSIFICATION WITH NAIVE BAYES")
    print("=" * 60)

    print("\n[Step 1] Loading Dataset...")
    loader = IrisDataLoader(test_size=0.25, random_state=42)
    df = loader.load_data()

    X = df[loader.feature_names].values
    y = df['species'].values
    loader.split_data(X, y)

    print("\n[Step 2] Training Naive Bayes Classifier...")
    print("-" * 60)

    classifier = GaussianNaiveBayes()
    X_train, y_train = loader.get_train_data()
    classifier.fit(X_train, y_train)

    print("\n[Step 3] Evaluating on Training Data...")
    print("-" * 60)
    train_accuracy = classifier.score(X_train, y_train)
    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

    print("\n[Step 4] Evaluating on Testing Data (25%)...")
    print("-" * 60)
    X_test, y_test = loader.get_test_data()
    test_accuracy = classifier.score(X_test, y_test)
    print(f"Testing Accuracy: {test_accuracy * 100:.2f}%")

    print("\n[Step 5] Sample Predictions...")
    print("-" * 60)
    predictions = classifier.predict(X_test[:5])
    probabilities = classifier.predict_proba(X_test[:5])

    for i in range(5):
        true_label = loader.target_names[y_test[i]]
        pred_label = loader.target_names[predictions[i]]
        probs = probabilities[i]

        print(f"\nSample {i+1}:")
        print(f"  True class: {true_label}")
        print(f"  Predicted: {pred_label}")
        print(f"  Probabilities:")
        for j, class_name in enumerate(loader.target_names):
            print(f"    {class_name}: {probs[j]*100:.2f}%")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    return classifier, loader


if __name__ == "__main__":
    model, data_loader = main()
