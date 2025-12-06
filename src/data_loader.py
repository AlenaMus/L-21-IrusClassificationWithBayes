"""
Data Loader Module for Iris Dataset
Handles loading, splitting, and managing the Iris dataset.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from typing import Tuple


class IrisDataLoader:
    """
    Loads and manages the Iris dataset.
    Provides methods for loading, splitting, and saving the dataset.
    """

    def __init__(self, test_size: float = 0.25, random_state: int = 42):
        """
        Initialize the data loader.

        Args:
            test_size: Proportion of dataset for testing (default: 0.25 = 25%)
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        self.feature_names = None
        self.target_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(self) -> pd.DataFrame:
        """
        Load the Iris dataset from sklearn.

        Returns:
            DataFrame containing the complete dataset
        """
        iris = load_iris()
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names

        df = pd.DataFrame(
            data=iris.data,
            columns=self.feature_names
        )
        df['species'] = iris.target
        df['species_name'] = df['species'].map(
            {i: name for i, name in enumerate(self.target_names)}
        )

        return df

    def save_dataset(self, df: pd.DataFrame, filepath: str) -> None:
        """
        Save dataset to CSV file.

        Args:
            df: DataFrame to save
            filepath: Path where to save the file
        """
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to: {filepath}")
        print(f"Total samples: {len(df)}")
        print(f"Features: {list(df.columns[:-2])}")
        print(f"Classes: {list(self.target_names)}")

    def split_data(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Split data into training and testing sets.

        Args:
            X: Feature matrix
            y: Target vector
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        print(f"\nData split complete:")
        print(f"Training samples: {len(self.X_train)} ({(1-self.test_size)*100:.0f}%)")
        print(f"Testing samples: {len(self.X_test)} ({self.test_size*100:.0f}%)")

    def get_train_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get training data.

        Returns:
            Tuple of (X_train, y_train)
        """
        return self.X_train, self.y_train

    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get testing data.

        Returns:
            Tuple of (X_test, y_test)
        """
        return self.X_test, self.y_test

    def get_feature_names(self) -> list:
        """Get feature names."""
        return self.feature_names

    def get_target_names(self) -> list:
        """Get target class names."""
        return self.target_names


if __name__ == "__main__":
    # Initialize loader with 75% training, 25% testing
    loader = IrisDataLoader(test_size=0.25, random_state=42)

    # Load the dataset
    print("Loading Iris dataset...")
    df = loader.load_data()

    # Save to data folder
    loader.save_dataset(df, "../data/iris_dataset.csv")

    # Split the data
    X = df[loader.feature_names].values
    y = df['species'].values
    loader.split_data(X, y)

    # Save training and testing sets separately
    train_df = pd.DataFrame(
        data=loader.X_train,
        columns=loader.feature_names
    )
    train_df['species'] = loader.y_train
    train_df['species_name'] = train_df['species'].map(
        {i: name for i, name in enumerate(loader.target_names)}
    )
    loader.save_dataset(train_df, "../data/iris_train.csv")

    test_df = pd.DataFrame(
        data=loader.X_test,
        columns=loader.feature_names
    )
    test_df['species'] = loader.y_test
    test_df['species_name'] = test_df['species'].map(
        {i: name for i, name in enumerate(loader.target_names)}
    )
    loader.save_dataset(test_df, "../data/iris_test.csv")

    print("\n✓ Dataset preparation complete!")
