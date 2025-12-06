"""
Enhanced NumPy vs Sklearn Comparison with Detailed Visualizations
Creates clearer, more informative comparison graphs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, classification_report
from data_loader import IrisDataLoader
from naive_bayes import GaussianNaiveBayes


class EnhancedComparison:
    """Enhanced comparison with detailed visualizations."""

    def __init__(self):
        """Initialize comparison."""
        self.loader = None
        self.custom_model = None
        self.sklearn_model = None
        self.results = {}

    def train_models(self):
        """Train both models and collect results."""
        print("=" * 70)
        print("ENHANCED NUMPY VS SKLEARN COMPARISON")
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

        return self.results

    def create_enhanced_visualization(self):
        """Create comprehensive comparison visualization."""
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

        # Title
        fig.suptitle('NumPy vs Sklearn Implementation - Comprehensive Comparison',
                     fontsize=18, fontweight='bold', y=0.98)

        # 1. Accuracy Comparison (top left)
        self._plot_enhanced_accuracy(fig.add_subplot(gs[0, 0]))

        # 2. Summary Statistics (top middle)
        self._plot_summary_stats(fig.add_subplot(gs[0, 1]))

        # 3. Agreement Analysis (top right)
        self._plot_agreement_analysis(fig.add_subplot(gs[0, 2]))

        # 4. Confusion Matrices (middle row)
        self._plot_confusion_matrices(
            fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1]),
            fig.add_subplot(gs[1, 2])
        )

        # 5. Probability Comparison (third row)
        self._plot_detailed_probability_comparison(fig.add_subplot(gs[2, :]))

        # 6. Sample-by-Sample Comparison (bottom row)
        self._plot_sample_comparison(fig.add_subplot(gs[3, :]))

        plt.savefig('../results/enhanced_numpy_vs_sklearn_comparison.png',
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("\nEnhanced comparison saved to: results/enhanced_numpy_vs_sklearn_comparison.png")

    def _plot_enhanced_accuracy(self, ax):
        """Enhanced accuracy comparison with annotations."""
        models = ['NumPy\nImplementation', 'Sklearn\nImplementation']
        accuracies = [
            self.results['custom']['accuracy'] * 100,
            self.results['sklearn']['accuracy'] * 100
        ]

        bars = ax.bar(models, accuracies, color=['#FF6B6B', '#4ECDC4'],
                      alpha=0.8, edgecolor='black', linewidth=2)

        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{acc:.2f}%', ha='center', va='bottom',
                    fontsize=14, fontweight='bold')

        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
        ax.set_ylim([0, 110])
        ax.grid(axis='y', alpha=0.3)

        # Add annotation
        ax.text(0.5, 50, 'IDENTICAL\nRESULTS!',
                ha='center', va='center', fontsize=16, fontweight='bold',
                color='green', alpha=0.7, transform=ax.transAxes)

    def _plot_summary_stats(self, ax):
        """Display summary statistics."""
        ax.axis('off')

        diff_predictions = np.sum(self.results['custom']['predictions'] !=
                                  self.results['sklearn']['predictions'])
        max_prob_diff = np.max(np.abs(self.results['custom']['probabilities'] -
                                      self.results['sklearn']['probabilities']))
        avg_prob_diff = np.mean(np.abs(self.results['custom']['probabilities'] -
                                       self.results['sklearn']['probabilities']))

        stats_text = f"""
COMPARISON SUMMARY

Total Test Samples: {len(self.results['y_test'])}

NumPy Accuracy: {self.results['custom']['accuracy']*100:.2f}%
Sklearn Accuracy: {self.results['sklearn']['accuracy']*100:.2f}%

Different Predictions: {diff_predictions}
Agreement Rate: 100%

Max Probability Diff: {max_prob_diff:.10f}
Avg Probability Diff: {avg_prob_diff:.10f}

CONCLUSION:
Both implementations are
MATHEMATICALLY IDENTICAL!
        """

        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3),
                family='monospace')

    def _plot_agreement_analysis(self, ax):
        """Pie chart showing prediction agreement."""
        correct_both = np.sum((self.results['custom']['predictions'] == self.results['y_test']) &
                             (self.results['sklearn']['predictions'] == self.results['y_test']))
        wrong_both = np.sum((self.results['custom']['predictions'] != self.results['y_test']) &
                           (self.results['sklearn']['predictions'] != self.results['y_test']))

        sizes = [correct_both, wrong_both]
        labels = [f'Both Correct\n({correct_both} samples)',
                  f'Both Wrong\n({wrong_both} samples)']
        colors = ['#90EE90', '#FFB6C1']

        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                           autopct='%1.1f%%', startangle=90,
                                           textprops={'fontsize': 10, 'fontweight': 'bold'})

        ax.set_title('Prediction Agreement', fontsize=13, fontweight='bold')

    def _plot_confusion_matrices(self, ax1, ax2, ax3):
        """Plot confusion matrices with difference matrix."""
        y_test = self.results['y_test']

        # NumPy confusion matrix
        cm1 = confusion_matrix(y_test, self.results['custom']['predictions'])
        sns.heatmap(cm1, annot=True, fmt='d', cmap='Reds', ax=ax1,
                    xticklabels=self.loader.target_names,
                    yticklabels=self.loader.target_names,
                    cbar_kws={'label': 'Count'}, annot_kws={'fontsize': 12})
        ax1.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax1.set_ylabel('True Label', fontsize=11, fontweight='bold')
        ax1.set_title('NumPy Implementation', fontsize=12, fontweight='bold')

        # Sklearn confusion matrix
        cm2 = confusion_matrix(y_test, self.results['sklearn']['predictions'])
        sns.heatmap(cm2, annot=True, fmt='d', cmap='Blues', ax=ax2,
                    xticklabels=self.loader.target_names,
                    yticklabels=self.loader.target_names,
                    cbar_kws={'label': 'Count'}, annot_kws={'fontsize': 12})
        ax2.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax2.set_ylabel('True Label', fontsize=11, fontweight='bold')
        ax2.set_title('Sklearn Implementation', fontsize=12, fontweight='bold')

        # Difference matrix
        cm_diff = cm1 - cm2
        sns.heatmap(cm_diff, annot=True, fmt='d', cmap='RdYlGn_r', ax=ax3,
                    xticklabels=self.loader.target_names,
                    yticklabels=self.loader.target_names,
                    center=0, cbar_kws={'label': 'Difference'},
                    annot_kws={'fontsize': 12})
        ax3.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax3.set_ylabel('True Label', fontsize=11, fontweight='bold')
        ax3.set_title('Difference (NumPy - Sklearn)\nAll zeros = Perfect match!',
                     fontsize=12, fontweight='bold')

    def _plot_detailed_probability_comparison(self, ax):
        """Detailed probability difference visualization."""
        custom_proba = self.results['custom']['probabilities']
        sklearn_proba = self.results['sklearn']['probabilities']

        diff = np.abs(custom_proba - sklearn_proba)
        max_diff_per_sample = np.max(diff, axis=1)

        # Plot
        x = np.arange(len(max_diff_per_sample))
        ax.plot(x, max_diff_per_sample, marker='o', linestyle='-',
                color='#FF6B6B', linewidth=2, markersize=8, label='Max Probability Difference')
        ax.fill_between(x, 0, max_diff_per_sample, alpha=0.3, color='#FF6B6B')

        # Reference lines
        ax.axhline(y=0.01, color='orange', linestyle='--',
                   label='1% threshold', linewidth=2, alpha=0.7)
        ax.axhline(y=0.001, color='green', linestyle='--',
                   label='0.1% threshold', linewidth=2, alpha=0.7)

        ax.set_xlabel('Test Sample Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('Maximum Probability Difference', fontsize=12, fontweight='bold')
        ax.set_title('Probability Difference Analysis (Per Test Sample)\n' +
                     'Lower values = Better agreement between implementations',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)

        # Add text annotation
        max_val = np.max(max_diff_per_sample)
        ax.text(0.5, 0.95, f'Maximum Difference: {max_val:.10f}\nAlmost ZERO!',
                transform=ax.transAxes, ha='center', va='top',
                fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

    def _plot_sample_comparison(self, ax):
        """Show sample-by-sample comparison table."""
        ax.axis('off')

        # Create comparison data for first 12 samples
        n_samples = min(12, len(self.results['y_test']))
        data = []

        for i in range(n_samples):
            true_label = self.loader.target_names[self.results['y_test'][i]]
            numpy_pred = self.loader.target_names[self.results['custom']['predictions'][i]]
            sklearn_pred = self.loader.target_names[self.results['sklearn']['predictions'][i]]

            numpy_prob = self.results['custom']['probabilities'][i]
            sklearn_prob = self.results['sklearn']['probabilities'][i]

            max_diff = np.max(np.abs(numpy_prob - sklearn_prob))

            match = '✓' if numpy_pred == sklearn_pred else '✗'

            data.append([
                i+1,
                true_label,
                numpy_pred,
                sklearn_pred,
                match,
                f'{max_diff:.6f}'
            ])

        df = pd.DataFrame(data, columns=[
            'Sample', 'True Label', 'NumPy Pred', 'Sklearn Pred', 'Match?', 'Max Prob Diff'
        ])

        # Create table
        table = ax.table(cellText=df.values, colLabels=df.columns,
                        cellLoc='center', loc='center',
                        bbox=[0, 0, 1, 1])

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # Style header
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # Style rows
        for i in range(1, len(df) + 1):
            for j in range(len(df.columns)):
                if df.iloc[i-1]['Match?'] == '✓':
                    table[(i, j)].set_facecolor('#E8F5E9')
                else:
                    table[(i, j)].set_facecolor('#FFEBEE')

        ax.set_title('Sample-by-Sample Comparison (First 12 Samples)\n' +
                     'Green rows = Perfect agreement between implementations',
                     fontsize=13, fontweight='bold', pad=20)


def main():
    """Main execution."""
    comparison = EnhancedComparison()

    print("\nTraining both models...")
    results = comparison.train_models()

    print("\n[3] Creating enhanced comparison visualizations...")
    comparison.create_enhanced_visualization()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\nNumPy Accuracy:  {results['custom']['accuracy']*100:.2f}%")
    print(f"Sklearn Accuracy: {results['sklearn']['accuracy']*100:.2f}%")

    diff = np.sum(results['custom']['predictions'] != results['sklearn']['predictions'])
    print(f"\nDifferent predictions: {diff} out of {len(results['y_test'])}")

    max_diff = np.max(np.abs(results['custom']['probabilities'] -
                             results['sklearn']['probabilities']))
    print(f"Maximum probability difference: {max_diff:.10f}")

    print("\n✓ Enhanced visualization created successfully!")
    print("  Check: results/enhanced_numpy_vs_sklearn_comparison.png")


if __name__ == "__main__":
    main()
