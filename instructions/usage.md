# Usage Guide

This guide explains how to use the Iris Classification with Naive Bayes project.

## Overview

The project provides several scripts for different purposes:
1. **main.py** - Complete analysis with all visualizations
2. **sklearn_comparison.py** - Compare NumPy vs sklearn implementations
3. **train_model.py** - Train and evaluate the model
4. **data_loader.py** - Load and prepare the dataset

## Before You Start

Make sure you have:
1. Completed the [setup instructions](setup.md)
2. Activated the virtual environment
3. Navigated to the `src/` directory

```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Navigate to source directory
cd src
```

## Running the Complete Analysis

The main script performs a comprehensive analysis:

```bash
python main.py
```

### What It Does:

1. **Loads Dataset**
   - Imports Iris dataset from sklearn
   - Splits into 75% training / 25% testing
   - Saves to `data/` folder

2. **Trains Custom Naive Bayes Classifier**
   - Calculates mean and variance for each feature per class
   - Uses Gaussian probability density function
   - Achieves 92.11% test accuracy

3. **Generates Visualizations**
   - Feature histograms showing distribution by group
   - Probability parameter tables
   - Prediction probability tables
   - All saved to `results/` folder

4. **Shows Detailed Calculations**
   - Displays step-by-step NumPy probability calculations
   - Shows Gaussian probability density for each feature
   - Demonstrates Bayes' theorem in action

### Output Files:

```
results/
├── feature_histograms.png
├── probability_parameters_table.png
├── prediction_probabilities_table.png
└── group_feature_parameters.csv
```

## Comparing NumPy vs Sklearn

To validate our custom implementation against scikit-learn:

```bash
python sklearn_comparison.py
```

### What It Does:

1. Trains both implementations on the same data
2. Compares predictions and probabilities
3. Generates comparison visualization
4. Saves predictions to CSV files

### Output:

```
======================================================================
RESULTS COMPARISON
======================================================================

NumPy Implementation Accuracy:  92.11%
Sklearn Implementation Accuracy: 92.11%

Number of different predictions: 0 out of 38
Maximum probability difference: 0.000000
```

### Generated Files:

```
results/
├── numpy_vs_sklearn_comparison.png
├── custom_predictions.csv
└── sklearn_predictions.csv
```

## Training the Model Only

For a simpler training and evaluation:

```bash
python train_model.py
```

This script:
- Loads and splits the dataset
- Trains the Naive Bayes classifier
- Evaluates on training and test sets
- Shows sample predictions with probabilities

## Working with the Dataset

To regenerate or inspect the dataset:

```bash
python data_loader.py
```

This will:
- Load the Iris dataset from sklearn
- Split into train/test sets
- Save CSV files to `data/` folder

## Understanding the Output

### Console Output

The scripts provide detailed console output:

```
[1] Loading Dataset...
Data split complete:
Training samples: 112 (75%)
Testing samples: 38 (25%)

[2] Training Naive Bayes Classifier...
Model trained on 112 samples
Classes: [0 1 2]
Features: 4

Training Accuracy: 97.32%
Testing Accuracy:  92.11%
```

### Visualizations

All visualizations are saved as high-resolution PNG files (300 DPI) in the `results/` folder.

#### Feature Histograms
- Shows distribution of each feature (sepal length, sepal width, petal length, petal width)
- Color-coded by species (setosa, versicolor, virginica)
- Helps understand feature separation between classes

#### Probability Parameters Table
- Displays mean and standard deviation for each feature per class
- These are the learned parameters used by Naive Bayes
- Essential for understanding how the classifier works

#### Prediction Probabilities Table
- Shows predictions for test samples
- Includes probability for each class
- Color-coded: green for correct, red for incorrect

#### Comparison Visualization
- Three panels comparing NumPy vs sklearn
- Accuracy bar chart
- Confusion matrices
- Probability difference plot

### CSV Files

Prediction results are saved in CSV format for further analysis:

**custom_predictions.csv:**
```csv
sepal length,sepal width,petal length,petal width,true_label,predicted_label,prob_setosa,prob_versicolor,prob_virginica
4.4,3.2,1.3,0.2,0,0,1.0000,0.0000,0.0000
...
```

**group_feature_parameters.csv:**
```csv
Group Number,Group Name,sepal length (Mean),sepal width (Mean),...
0,setosa,4.9947,3.4500,...
1,versicolor,5.9973,2.7432,...
2,virginica,6.6649,2.9946,...
```

## Advanced Usage

### Using the Classes Programmatically

You can import and use the classes in your own Python scripts:

```python
from data_loader import IrisDataLoader
from naive_bayes import GaussianNaiveBayes

# Load data
loader = IrisDataLoader(test_size=0.25, random_state=42)
df = loader.load_data()
X = df[loader.feature_names].values
y = df['species'].values
loader.split_data(X, y)

# Train model
model = GaussianNaiveBayes()
X_train, y_train = loader.get_train_data()
model.fit(X_train, y_train)

# Make predictions
X_test, y_test = loader.get_test_data()
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
accuracy = model.score(X_test, y_test)

print(f"Accuracy: {accuracy * 100:.2f}%")
```

### Customizing Parameters

You can modify the train/test split ratio:

```python
# Use 80% for training, 20% for testing
loader = IrisDataLoader(test_size=0.20, random_state=42)
```

## Common Tasks

### View All Results

```bash
# Windows
explorer results\

# Linux
xdg-open results/

# Mac
open results/
```

### Re-run Analysis with Fresh Data

```bash
# Delete old results
rm -rf results/*

# Run analysis again
python main.py
```

### Export Results for Presentation

All visualizations are high-quality PNG files suitable for:
- PowerPoint presentations
- Research papers
- Web pages
- Documentation

## Tips and Best Practices

1. **Always activate the virtual environment** before running scripts
2. **Check the results/ folder** after running scripts to see generated files
3. **Read the console output** for detailed information about the process
4. **Review the CSV files** for raw prediction data
5. **Compare the implementations** to validate correctness

## Next Steps

- Review the [Architecture Documentation](architecture.md) to understand the code structure
- Modify the code to experiment with different parameters
- Try the classifier on your own datasets
- Extend the visualizations with additional plots

## Getting Help

If you encounter issues:
1. Check the [Setup Guide](setup.md) for installation problems
2. Read the [Architecture Documentation](architecture.md) for code understanding
3. Review the main [README.md](../README.md) for project overview
