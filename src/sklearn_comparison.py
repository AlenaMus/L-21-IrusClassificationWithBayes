"""
Sklearn Naive Bayes Comparison
Compares custom NumPy implementation with sklearn's GaussianNB.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, classification_report
from data_loader import IrisDataLoader
from naive_bayes import GaussianNaiveBayes


class NaiveBayesComparison:
    """
    Compares custom NumPy and sklearn Naive Bayes implementations.
    """

    def __init__(self):
        """Initialize comparison class."""
        self.loader = None
        self.custom_model = None
        self.sklearn_model = None
        self.results = {}

    def train_both_models(self):
        """Train both custom and sklearn models."""
        print("=" * 70)
        print("NAIVE BAYES COMPARISON: NumPy vs Sklearn")
        print("=" * 70)

        self.loader = IrisDataLoader(test_size=0.25, random_state=42)
        df = self.loader.load_data()

        X = df[self.loader.feature_names].values
        y = df['species'].values
        self.loader.split_data(X, y)

        X_train, y_train = self.loader.get_train_data()
        X_test, y_test = self.loader.get_test_data()

        print("\n[1] Training Custom NumPy Implementation...")
        self.custom_model = GaussianNaiveBayes()
        self.custom_model.fit(X_train, y_train)

        custom_pred = self.custom_model.predict(X_test)
        custom_proba = self.custom_model.predict_proba(X_test)
        custom_acc = self.custom_model.score(X_test, y_test)

        print("\n[2] Training Sklearn Implementation...")
        self.sklearn_model = GaussianNB()
        self.sklearn_model.fit(X_train, y_train)

        sklearn_pred = self.sklearn_model.predict(X_test)
        sklearn_proba = self.sklearn_model.predict_proba(X_test)
        sklearn_acc = self.sklearn_model.score(X_test, y_test)

        self.results = {
            'custom': {
                'predictions': custom_pred,
                'probabilities': custom_proba,
                'accuracy': custom_acc
            },
            'sklearn': {
                'predictions': sklearn_pred,
                'probabilities': sklearn_proba,
                'accuracy': sklearn_acc
            },
            'X_test': X_test,
            'y_test': y_test
        }

        self._save_predictions()

        return self.results

    def _save_predictions(self):
        """Save predictions to CSV files."""
        X_test = self.results['X_test']
        y_test = self.results['y_test']

        for model_name in ['custom', 'sklearn']:
            pred = self.results[model_name]['predictions']
            proba = self.results[model_name]['probabilities']

            df = pd.DataFrame(
                data=X_test,
                columns=self.loader.feature_names
            )
            df['true_label'] = y_test
            df['predicted_label'] = pred
            df['true_name'] = [self.loader.target_names[i] for i in y_test]
            df['predicted_name'] = [self.loader.target_names[i] for i in pred]

            for i, class_name in enumerate(self.loader.target_names):
                df[f'prob_{class_name}'] = proba[:, i]

            df.to_csv(f'../results/{model_name}_predictions.csv', index=False)
            print(f"Saved {model_name} predictions to: results/{model_name}_predictions.csv")

    def create_comparison_visualizations(self):
        """Create visualizations comparing both models."""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        self._plot_accuracy_comparison(fig.add_subplot(gs[0, :]))
        self._plot_confusion_matrices(fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
        self._plot_probability_comparison(fig.add_subplot(gs[2, :]))

        plt.savefig('../results/numpy_vs_sklearn_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Comparison visualization saved to: results/numpy_vs_sklearn_comparison.png")

    def _plot_accuracy_comparison(self, ax):
        """Plot accuracy comparison bar chart."""
        models = ['NumPy\nImplementation', 'Sklearn\nImplementation']
        accuracies = [
            self.results['custom']['accuracy'] * 100,
            self.results['sklearn']['accuracy'] * 100
        ]

        bars = ax.bar(models, accuracies, color=['#FF6B6B', '#4ECDC4'], alpha=0.7, edgecolor='black', linewidth=2)

        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.2f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title('Accuracy Comparison: NumPy vs Sklearn', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.grid(axis='y', alpha=0.3)

    def _plot_confusion_matrices(self, ax1, ax2):
        """Plot confusion matrices for both models."""
        y_test = self.results['y_test']

        for ax, model_name, title in [(ax1, 'custom', 'NumPy'), (ax2, 'sklearn', 'Sklearn')]:
            cm = confusion_matrix(y_test, self.results[model_name]['predictions'])

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=self.loader.target_names,
                        yticklabels=self.loader.target_names,
                        cbar_kws={'label': 'Count'})

            ax.set_xlabel('Predicted', fontsize=11, fontweight='bold')
            ax.set_ylabel('True', fontsize=11, fontweight='bold')
            ax.set_title(f'{title} Confusion Matrix', fontsize=12, fontweight='bold')

    def _plot_probability_comparison(self, ax):
        """Plot probability differences between models."""
        custom_proba = self.results['custom']['probabilities']
        sklearn_proba = self.results['sklearn']['probabilities']

        diff = np.abs(custom_proba - sklearn_proba)
        max_diff_per_sample = np.max(diff, axis=1)

        ax.plot(max_diff_per_sample, marker='o', linestyle='-', color='#FF6B6B', linewidth=2, markersize=6)
        ax.axhline(y=0.01, color='green', linestyle='--', label='1% threshold', linewidth=2)

        ax.set_xlabel('Test Sample Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('Max Probability Difference', fontsize=12, fontweight='bold')
        ax.set_title('Maximum Probability Difference Between Models (per sample)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()


def main():
    """Main execution function."""
    comparison = NaiveBayesComparison()

    print("\nTraining both models...")
    results = comparison.train_both_models()

    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print(f"\nNumPy Implementation Accuracy:  {results['custom']['accuracy']*100:.2f}%")
    print(f"Sklearn Implementation Accuracy: {results['sklearn']['accuracy']*100:.2f}%")

    diff_predictions = np.sum(results['custom']['predictions'] != results['sklearn']['predictions'])
    print(f"\nNumber of different predictions: {diff_predictions} out of {len(results['y_test'])}")

    max_prob_diff = np.max(np.abs(results['custom']['probabilities'] - results['sklearn']['probabilities']))
    print(f"Maximum probability difference: {max_prob_diff:.6f}")

    print("\n[3] Creating comparison visualizations...")
    comparison.create_comparison_visualizations()

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
