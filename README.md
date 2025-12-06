# Iris Classification with Naive Bayes

A complete implementation of Gaussian Naive Bayes classifier for the Iris dataset, featuring both custom NumPy implementation and sklearn comparison.

## Project Overview

This project demonstrates machine learning classification using the famous Iris dataset. It includes:
- Custom Gaussian Naive Bayes implementation using NumPy
- Comparison with scikit-learn's implementation
- Comprehensive visualizations and probability analysis
- 75/25 train/test split with 92.11% accuracy

## Installation

### 1. Clone or Download the Repository

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Project Structure

```
L-21-IrusClassificationWithBayes/
├── venv/                          # Virtual environment
├── data/                          # Dataset files
│   ├── iris_dataset.csv          # Complete Iris dataset (150 samples)
│   ├── iris_train.csv            # Training set (112 samples - 75%)
│   └── iris_test.csv             # Testing set (38 samples - 25%)
├── results/                       # Visualizations and outputs
│   ├── feature_histograms.png
│   ├── probability_parameters_table.png
│   ├── prediction_probabilities_table.png
│   ├── numpy_vs_sklearn_comparison.png
│   ├── custom_predictions.csv
│   ├── sklearn_predictions.csv
│   └── group_feature_parameters.csv
├── src/                           # Source code
│   ├── __init__.py
│   ├── data_loader.py            # Data loading and splitting
│   ├── naive_bayes.py            # Custom Naive Bayes implementation
│   ├── visualizer.py             # Visualization utilities
│   ├── main.py                   # Main analysis script
│   ├── train_model.py            # Training script
│   └── sklearn_comparison.py     # NumPy vs sklearn comparison
├── instructions/                  # Documentation
│   ├── setup.md
│   ├── usage.md
│   └── architecture.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Usage

### Quick Start - Run Complete Analysis

```bash
cd src
python main.py
```

This will:
1. Load and split the Iris dataset (75% train / 25% test)
2. Train the custom Naive Bayes classifier
3. Generate all visualizations
4. Display probability calculations
5. Save results to `results/` folder

### Compare NumPy vs Sklearn Implementation

```bash
cd src
python sklearn_comparison.py
```

This compares the custom NumPy implementation with scikit-learn's GaussianNB.

### Train Model Only

```bash
cd src
python train_model.py
```

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | 97.32% |
| Testing Accuracy | 92.11% |
| Training Samples | 112 (75%) |
| Testing Samples | 38 (25%) |

### Dataset Information

- **Total Samples:** 150
- **Features:** 4
  - Sepal Length (cm)
  - Sepal Width (cm)
  - Petal Length (cm)
  - Petal Width (cm)
- **Classes:** 3
  - Setosa
  - Versicolor
  - Virginica

## Visualizations

### 1. Feature Histograms by Group

Distribution of each feature across the three Iris species:

![Feature Histograms](results/feature_histograms.png)

### 2. Naive Bayes Probability Parameters

Mean and standard deviation for each feature per group (learned during training):

![Probability Parameters Table](results/probability_parameters_table.png)

### 3. Prediction Probabilities

Sample predictions showing probability distributions for each class:

![Prediction Probabilities](results/prediction_probabilities_table.png)

### 4. NumPy vs Sklearn Comparison

Validation of custom implementation against scikit-learn:

![NumPy vs Sklearn Comparison](results/numpy_vs_sklearn_comparison.png)

**Comparison Results:**
- NumPy Implementation Accuracy: **92.11%**
- Sklearn Implementation Accuracy: **92.11%**
- Different Predictions: **0 out of 38**
- Maximum Probability Difference: **0.000000**

**Conclusion:** Our custom NumPy implementation produces **identical results** to scikit-learn!

## Naive Bayes Algorithm Explanation

### How It Works

Gaussian Naive Bayes uses **Bayes' Theorem** with the assumption of feature independence:

```
P(Class | Features) = P(Features | Class) × P(Class) / P(Features)
```

For each feature, we calculate the **Gaussian probability density**:

```
P(x | class) = (1 / √(2π × variance)) × exp(-((x - mean)² / (2 × variance)))
```

### Group Feature Parameters

| Group | Sepal Length | Sepal Width | Petal Length | Petal Width | Prior Prob |
|-------|--------------|-------------|--------------|-------------|------------|
| **Setosa (0)** | μ=5.00, σ²=0.091 | μ=3.45, σ²=0.128 | μ=1.48, σ²=0.023 | μ=0.25, σ²=0.012 | 0.3393 |
| **Versicolor (1)** | μ=6.00, σ²=0.248 | μ=2.74, σ²=0.084 | μ=4.26, σ²=0.205 | μ=1.31, σ²=0.034 | 0.3304 |
| **Virginica (2)** | μ=6.66, σ²=0.408 | μ=3.00, σ²=0.115 | μ=5.61, σ²=0.315 | μ=2.05, σ²=0.070 | 0.3304 |

*μ = mean, σ² = variance*

## Code Architecture

### Data Loader (`data_loader.py`)
- Loads Iris dataset from sklearn
- Splits into 75% training / 25% testing
- Saves datasets to CSV files
- Provides data access methods

### Naive Bayes Classifier (`naive_bayes.py`)
- Custom implementation using NumPy
- Calculates mean and variance per class
- Implements Gaussian probability density function
- Provides `fit()`, `predict()`, and `predict_proba()` methods

### Visualizer (`visualizer.py`)
- Creates feature histograms
- Generates probability parameter tables
- Visualizes prediction results
- Saves all outputs as images

### Comparison Tool (`sklearn_comparison.py`)
- Trains both NumPy and sklearn models
- Compares predictions and probabilities
- Generates comparison visualizations
- Saves prediction results to CSV

## Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
scikit-learn>=0.24.0
seaborn>=0.11.0
```

See `requirements.txt` for complete list with exact versions.

## Code Quality

All classes follow strict standards:
- ✅ Maximum 150 lines per class
- ✅ Comprehensive docstrings
- ✅ Type hints where appropriate
- ✅ PEP 8 style guidelines
- ✅ Modular design with separation of concerns

## License

This project is created for educational purposes as part of an AI Development Course.

## Author

AI Development Course - Lesson 21

---

**Generated with NumPy and Scikit-learn** 🐍
