"""
Visualization Module for Iris Classification
Creates histograms and tables for Naive Bayes analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List


class IrisVisualizer:
    """
    Creates visualizations and tables for Iris classification.
    """

    def __init__(self, feature_names: List[str], target_names: List[str]):
        """
        Initialize visualizer.

        Args:
            feature_names: List of feature names
            target_names: List of target class names
        """
        self.feature_names = feature_names
        self.target_names = target_names
        sns.set_style("whitegrid")
        plt.rcParams['figure.facecolor'] = 'white'

    def create_feature_histograms(
        self,
        X: np.ndarray,
        y: np.ndarray,
        save_path: str
    ) -> None:
        """
        Create histograms for each feature divided by iris groups.

        Args:
            X: Feature matrix
            y: Target vector
            save_path: Path to save the figure
        """
        n_features = len(self.feature_names)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()

        colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']

        for idx, feature_name in enumerate(self.feature_names):
            ax = axes[idx]

            for class_idx, class_name in enumerate(self.target_names):
                feature_data = X[y == class_idx, idx]

                ax.hist(
                    feature_data,
                    bins=15,
                    alpha=0.6,
                    label=class_name,
                    color=colors[class_idx],
                    edgecolor='black'
                )

            ax.set_xlabel(feature_name, fontsize=11, fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
            ax.set_title(
                f'Distribution of {feature_name}',
                fontsize=12,
                fontweight='bold'
            )
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Histograms saved to: {save_path}")

    def create_probability_table(
        self,
        feature_stats: Dict,
        class_priors: Dict,
        save_path: str
    ) -> pd.DataFrame:
        """
        Create table showing mean and std for each feature per group.

        Args:
            feature_stats: Dictionary with statistics per class
            class_priors: Dictionary with prior probabilities
            save_path: Path to save the table image

        Returns:
            DataFrame with statistics
        """
        data = []

        for class_idx in sorted(feature_stats.keys()):
            row = {
                'Group': self.target_names[class_idx],
                'Group Number': class_idx,
                'Prior Probability': f"{class_priors[class_idx]:.4f}"
            }

            means = feature_stats[class_idx]['mean']
            stds = np.sqrt(feature_stats[class_idx]['var'])

            for i, feature_name in enumerate(self.feature_names):
                row[f'{feature_name}\n(Mean)'] = f"{means[i]:.3f}"
                row[f'{feature_name}\n(Std)'] = f"{stds[i]:.3f}"

            data.append(row)

        df = pd.DataFrame(data)

        fig, ax = plt.subplots(figsize=(16, 4))
        ax.axis('tight')
        ax.axis('off')

        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')

        for i in range(1, len(df) + 1):
            for j in range(len(df.columns)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#F0F0F0')

        plt.title(
            'Naive Bayes Parameters: Mean and Standard Deviation per Group',
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Probability table saved to: {save_path}")

        return df

    def create_prediction_table(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        save_path: str,
        n_samples: int = 10
    ) -> pd.DataFrame:
        """
        Create table showing prediction probabilities for test samples.

        Args:
            X_test: Test feature matrix
            y_test: True labels
            predictions: Predicted labels
            probabilities: Prediction probabilities
            save_path: Path to save table
            n_samples: Number of samples to show

        Returns:
            DataFrame with predictions
        """
        data = []

        for i in range(min(n_samples, len(X_test))):
            row = {
                'Sample': i + 1,
                'True Group': self.target_names[y_test[i]],
                'Predicted': self.target_names[predictions[i]]
            }

            for j, class_name in enumerate(self.target_names):
                row[f'P({class_name})'] = f"{probabilities[i][j]:.4f}"

            row['Correct'] = 'Yes' if y_test[i] == predictions[i] else 'No'

            data.append(row)

        df = pd.DataFrame(data)

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.axis('tight')
        ax.axis('off')

        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.5)

        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#FF6B6B')
            table[(0, i)].set_text_props(weight='bold', color='white')

        for i in range(1, len(df) + 1):
            if df.iloc[i-1]['Correct'] == 'Yes':
                for j in range(len(df.columns)):
                    table[(i, j)].set_facecolor('#E8F5E9')
            else:
                for j in range(len(df.columns)):
                    table[(i, j)].set_facecolor('#FFEBEE')

        plt.title(
            'Prediction Probabilities for Test Samples',
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Prediction table saved to: {save_path}")

        return df
