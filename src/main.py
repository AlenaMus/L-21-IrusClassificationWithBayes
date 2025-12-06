"""
Main Script for Iris Classification with Naive Bayes
Performs complete analysis with visualizations and probability tables.
"""

import numpy as np
import pandas as pd
from data_loader import IrisDataLoader
from naive_bayes import GaussianNaiveBayes
from visualizer import IrisVisualizer


def print_numpy_probability_calculations(classifier, loader, X_sample):
    """
    Show Naive Bayes probability calculations using numpy.

    Args:
        classifier: Trained Naive Bayes classifier
        loader: Data loader with feature/target names
        X_sample: Sample to classify
    """
    print("\n" + "=" * 70)
    print("NAIVE BAYES PROBABILITY CALCULATIONS (Using NumPy)")
    print("=" * 70)

    for class_idx in classifier.classes:
        class_name = loader.target_names[class_idx]
        print(f"\n{class_name.upper()} (Group {class_idx}):")
        print("-" * 70)

        mean = classifier.feature_stats[class_idx]['mean']
        var = classifier.feature_stats[class_idx]['var']
        std = np.sqrt(var)

        print(f"Prior Probability P({class_name}): {classifier.class_priors[class_idx]:.4f}")
        print(f"\nFeature Statistics:")

        for i, feature_name in enumerate(loader.feature_names):
            print(f"  {feature_name}:")
            print(f"    Mean: {mean[i]:.4f}")
            print(f"    Std:  {std[i]:.4f}")
            print(f"    Var:  {var[i]:.4f}")

        print(f"\nFor sample value: {X_sample}")
        print(f"Gaussian Probability Density:")

        log_prob = np.log(classifier.class_priors[class_idx])

        for i, feature_name in enumerate(loader.feature_names):
            x = X_sample[i]
            exponent = -((x - mean[i]) ** 2) / (2 * var[i])
            prob = (1 / np.sqrt(2 * np.pi * var[i])) * np.exp(exponent)

            print(f"  P({feature_name}={x:.2f} | {class_name}):")
            print(f"    = (1/sqrt(2*pi*{var[i]:.4f})) * exp(-(({x:.2f}-{mean[i]:.4f})^2)/(2*{var[i]:.4f}))")
            print(f"    = {prob:.6f}")

            log_prob += np.log(prob + 1e-9)

        print(f"\nLog Probability: {log_prob:.4f}")


def main():
    """Main execution function."""
    print("=" * 70)
    print("IRIS CLASSIFICATION WITH NAIVE BAYES - COMPLETE ANALYSIS")
    print("=" * 70)

    print("\n[1] Loading and Splitting Dataset (75% train, 25% test)...")
    loader = IrisDataLoader(test_size=0.25, random_state=42)
    df = loader.load_data()

    X = df[loader.feature_names].values
    y = df['species'].values
    loader.split_data(X, y)

    X_train, y_train = loader.get_train_data()
    X_test, y_test = loader.get_test_data()

    print("\n[2] Training Gaussian Naive Bayes Classifier...")
    classifier = GaussianNaiveBayes()
    classifier.fit(X_train, y_train)

    train_accuracy = classifier.score(X_train, y_train)
    test_accuracy = classifier.score(X_test, y_test)

    print(f"\nTraining Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Testing Accuracy:  {test_accuracy * 100:.2f}%")

    print("\n[3] Creating Visualizations...")
    visualizer = IrisVisualizer(loader.feature_names, loader.target_names)

    print("\n  Creating feature histograms by group...")
    visualizer.create_feature_histograms(
        X_train, y_train,
        save_path="../results/feature_histograms.png"
    )

    print("\n  Creating Naive Bayes probability parameters table...")
    prob_df = visualizer.create_probability_table(
        classifier.feature_stats,
        classifier.class_priors,
        save_path="../results/probability_parameters_table.png"
    )

    print("\n  Displaying probability parameters:")
    print(prob_df.to_string(index=False))

    print("\n[4] Making Predictions on Test Set...")
    predictions = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)

    print("\n  Creating prediction probability table...")
    pred_df = visualizer.create_prediction_table(
        X_test, y_test, predictions, probabilities,
        save_path="../results/prediction_probabilities_table.png",
        n_samples=15
    )

    print("\n  Sample predictions:")
    print(pred_df.head(10).to_string(index=False))

    print("\n[5] Detailed Probability Calculation Example...")
    sample_idx = 0
    X_sample = X_test[sample_idx]
    print_numpy_probability_calculations(classifier, loader, X_sample)

    print("\n[6] Creating Summary Statistics Table...")

    summary_data = []
    for class_idx in sorted(classifier.classes):
        class_name = loader.target_names[class_idx]

        row_data = {
            'Group Number': class_idx,
            'Group Name': class_name,
        }

        for i, feature_name in enumerate(loader.feature_names):
            mean = classifier.feature_stats[class_idx]['mean'][i]
            row_data[f'{feature_name} (Mean)'] = f"{mean:.4f}"

        for i, feature_name in enumerate(loader.feature_names):
            var = classifier.feature_stats[class_idx]['var'][i]
            row_data[f'{feature_name} (Var)'] = f"{var:.4f}"

        row_data['Prior Prob'] = f"{classifier.class_priors[class_idx]:.4f}"

        summary_data.append(row_data)

    summary_df = pd.DataFrame(summary_data)

    print("\nGROUP FEATURE PROBABILITY PARAMETERS TABLE")
    print("Each row: Probability parameters for each group")
    print("Columns: Features (Mean & Variance) + Group Info")
    print("-" * 70)
    print(summary_df.to_string(index=False))

    summary_df.to_csv('../results/group_feature_parameters.csv', index=False)
    print("\nTable saved to: ../results/group_feature_parameters.csv")

    print("\n" + "=" * 70)
    print("COMPLETE ANALYSIS FINISHED")
    print("=" * 70)
    print("\nGenerated files in results/ folder:")
    print("  - feature_histograms.png")
    print("  - probability_parameters_table.png")
    print("  - prediction_probabilities_table.png")
    print("  - group_feature_parameters.csv")


if __name__ == "__main__":
    main()
