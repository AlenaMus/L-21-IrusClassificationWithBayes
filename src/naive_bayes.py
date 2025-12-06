"""
Gaussian Naive Bayes Classifier
Implements Naive Bayes algorithm from scratch for Iris classification.
"""

import numpy as np
from typing import Dict, Tuple


class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes classifier implementation.
    Uses probability theory and Bayes' theorem for classification.
    """

    def __init__(self):
        """Initialize the classifier."""
        self.classes = None
        self.class_priors = {}
        self.feature_stats = {}
        self.n_features = None
        self.is_trained = False

    def _calculate_statistics(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Calculate mean and variance for each feature per class.

        Args:
            X: Feature matrix
            y: Target vector
        """
        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        for class_label in self.classes:
            X_class = X[y == class_label]

            self.class_priors[class_label] = len(X_class) / len(X)

            self.feature_stats[class_label] = {
                'mean': np.mean(X_class, axis=0),
                'var': np.var(X_class, axis=0) + 1e-9
            }

    def _calculate_probability(
        self,
        x: float,
        mean: float,
        var: float
    ) -> float:
        """
        Calculate Gaussian probability density function.

        Args:
            x: Feature value
            mean: Mean of the feature
            var: Variance of the feature

        Returns:
            Probability density
        """
        exponent = np.exp(-((x - mean) ** 2) / (2 * var))
        return (1 / np.sqrt(2 * np.pi * var)) * exponent

    def _calculate_class_probability(
        self,
        x: np.ndarray,
        class_label: int
    ) -> float:
        """
        Calculate probability of sample belonging to a class.

        Args:
            x: Feature vector
            class_label: Class to calculate probability for

        Returns:
            Log probability of the class
        """
        mean = self.feature_stats[class_label]['mean']
        var = self.feature_stats[class_label]['var']

        log_prob = np.log(self.class_priors[class_label])

        for i in range(self.n_features):
            prob = self._calculate_probability(x[i], mean[i], var[i])
            log_prob += np.log(prob + 1e-9)

        return log_prob

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the Naive Bayes classifier.

        Args:
            X: Training feature matrix
            y: Training target vector
        """
        self._calculate_statistics(X, y)
        self.is_trained = True
        print(f"Model trained on {len(X)} samples")
        print(f"Classes: {self.classes}")
        print(f"Features: {self.n_features}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.

        Args:
            X: Feature matrix to predict

        Returns:
            Predicted class labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        predictions = []
        for x in X:
            class_probs = {}
            for class_label in self.classes:
                class_probs[class_label] = self._calculate_class_probability(
                    x, class_label
                )
            predictions.append(max(class_probs, key=class_probs.get))

        return np.array(predictions)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.

        Args:
            X: Feature matrix

        Returns:
            Probability matrix (n_samples, n_classes)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        probabilities = []
        for x in X:
            class_log_probs = {}
            for class_label in self.classes:
                class_log_probs[class_label] = self._calculate_class_probability(
                    x, class_label
                )

            max_log_prob = max(class_log_probs.values())
            class_probs = {
                k: np.exp(v - max_log_prob)
                for k, v in class_log_probs.items()
            }

            total = sum(class_probs.values())
            class_probs = {k: v / total for k, v in class_probs.items()}

            probabilities.append([class_probs[c] for c in self.classes])

        return np.array(probabilities)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.

        Args:
            X: Feature matrix
            y: True labels

        Returns:
            Accuracy score
        """
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy
