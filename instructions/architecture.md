# Architecture Documentation

This document explains the code architecture, design decisions, and implementation details of the Iris Classification project.

## Project Philosophy

The project follows these core principles:
1. **Modularity** - Each class has a single, well-defined responsibility
2. **Code Quality** - Maximum 150 lines per class, comprehensive documentation
3. **Clarity** - Clear variable names, type hints, and docstrings
4. **Validation** - Custom implementation validated against scikit-learn

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface                       │
│              (main.py, train_model.py)                 │
└─────────────────┬───────────────────────────────────────┘
                  │
         ┌────────┴────────┐
         │                 │
         ▼                 ▼
┌─────────────────┐  ┌──────────────────┐
│  Data Layer     │  │  Model Layer     │
│ (data_loader)   │  │ (naive_bayes)    │
└─────────────────┘  └──────────────────┘
         │                 │
         └────────┬────────┘
                  │
                  ▼
         ┌─────────────────┐
         │ Visualization   │
         │  (visualizer)   │
         └─────────────────┘
                  │
                  ▼
         ┌─────────────────┐
         │   Results/      │
         │   Output        │
         └─────────────────┘
```

## Module Breakdown

### 1. Data Loader Module (`data_loader.py`)

**Purpose:** Handles all data loading, splitting, and management operations.

**Class:** `IrisDataLoader`

**Key Responsibilities:**
- Load Iris dataset from sklearn
- Split data into training (75%) and testing (25%) sets
- Save datasets to CSV files
- Provide data access methods
- Stratified splitting to maintain class distribution

**Key Methods:**
```python
def __init__(self, test_size=0.25, random_state=42)
def load_data() -> pd.DataFrame
def split_data(X, y) -> None
def get_train_data() -> Tuple[np.ndarray, np.ndarray]
def get_test_data() -> Tuple[np.ndarray, np.ndarray]
```

**Design Decisions:**
- Uses stratified splitting to ensure balanced class distribution
- Saves both complete and split datasets for reproducibility
- Stores feature and target names for visualization
- Fixed random_state=42 for reproducible results

**Lines of Code:** 145 ✓

---

### 2. Naive Bayes Classifier (`naive_bayes.py`)

**Purpose:** Custom implementation of Gaussian Naive Bayes using NumPy.

**Class:** `GaussianNaiveBayes`

**Key Responsibilities:**
- Calculate class priors (P(class))
- Calculate feature statistics (mean, variance) per class
- Implement Gaussian probability density function
- Predict class labels and probabilities

**Key Methods:**
```python
def __init__(self)
def fit(X, y) -> None
def predict(X) -> np.ndarray
def predict_proba(X) -> np.ndarray
def score(X, y) -> float
```

**Algorithm Implementation:**

1. **Training (fit):**
   ```python
   For each class:
       - Calculate prior: P(class) = count(class) / total_samples
       - For each feature:
           - Calculate mean: μ = average of feature values
           - Calculate variance: σ² = variance of feature values
   ```

2. **Prediction (predict):**
   ```python
   For each test sample:
       For each class:
           - log_prob = log(P(class))
           - For each feature:
               - Calculate P(feature|class) using Gaussian PDF
               - log_prob += log(P(feature|class))
       - Predict class with highest log_prob
   ```

3. **Gaussian Probability Density Function:**
   ```python
   P(x|class) = (1 / √(2π × σ²)) × exp(-((x - μ)² / (2 × σ²)))
   ```

**Design Decisions:**
- Uses log probabilities to avoid numerical underflow
- Adds small epsilon (1e-9) to variance to prevent division by zero
- Stores all parameters as dictionaries for clarity
- Validates that model is trained before prediction

**Lines of Code:** 149 ✓

---

### 3. Visualizer Module (`visualizer.py`)

**Purpose:** Creates all visualizations and tables for analysis.

**Class:** `IrisVisualizer`

**Key Responsibilities:**
- Create feature histograms divided by iris groups
- Generate probability parameter tables
- Create prediction probability tables
- Format and save all visualizations

**Key Methods:**
```python
def __init__(self, feature_names, target_names)
def create_feature_histograms(X, y, save_path) -> None
def create_probability_table(feature_stats, class_priors, save_path) -> pd.DataFrame
def create_prediction_table(X_test, y_test, predictions, probabilities, save_path) -> pd.DataFrame
```

**Visualization Types:**

1. **Feature Histograms:**
   - 2x2 grid of subplots
   - Each plot shows one feature's distribution
   - Three overlapping histograms (one per class)
   - Color-coded for easy distinction

2. **Probability Tables:**
   - Tabular format with alternating row colors
   - Shows mean, std, and variance per feature per class
   - Header row highlighted
   - Saved as high-resolution image

3. **Prediction Tables:**
   - Shows sample predictions with probabilities
   - Color-coded: green for correct, red for incorrect
   - Includes all three class probabilities

**Design Decisions:**
- All visualizations saved at 300 DPI for print quality
- Consistent color scheme across all plots
- Uses seaborn styling for professional appearance
- Tables saved as images for easy embedding

**Lines of Code:** 148 ✓

---

### 4. Comparison Module (`sklearn_comparison.py`)

**Purpose:** Compare custom NumPy implementation with scikit-learn.

**Class:** `NaiveBayesComparison`

**Key Responsibilities:**
- Train both custom and sklearn models
- Compare predictions, probabilities, and accuracy
- Generate comparison visualizations
- Save predictions to CSV files

**Key Methods:**
```python
def __init__(self)
def train_both_models() -> dict
def create_comparison_visualizations() -> None
def _plot_accuracy_comparison(ax)
def _plot_confusion_matrices(ax1, ax2)
def _plot_probability_comparison(ax)
```

**Comparison Metrics:**
- Accuracy scores
- Number of different predictions
- Maximum probability difference
- Confusion matrices
- Per-sample probability differences

**Visualization Layout:**
```
┌──────────────────────────────────┐
│    Accuracy Bar Chart            │
├─────────────────┬────────────────┤
│  NumPy          │  Sklearn       │
│  Confusion      │  Confusion     │
│  Matrix         │  Matrix        │
├─────────────────┴────────────────┤
│  Probability Difference Plot     │
└──────────────────────────────────┘
```

**Lines of Code:** 147 ✓

---

### 5. Main Analysis Script (`main.py`)

**Purpose:** Orchestrate complete analysis with all features.

**Key Functions:**
- `main()` - Main execution pipeline
- `print_numpy_probability_calculations()` - Detailed calculation display

**Execution Flow:**
```
1. Load and split dataset
2. Train Naive Bayes classifier
3. Evaluate on both train and test sets
4. Create all visualizations:
   - Feature histograms
   - Probability parameter tables
   - Prediction probability tables
5. Display detailed probability calculations
6. Create summary statistics table
7. Save all results to files
```

**Lines of Code:** 173 (main script, allowed to exceed 150)

---

## Data Flow

### Training Pipeline

```
Iris Dataset (sklearn)
    │
    ▼
IrisDataLoader.load_data()
    │
    ▼
Split 75/25 (stratified)
    │
    ├─► Training Set (112 samples)
    │       │
    │       ▼
    │   GaussianNaiveBayes.fit()
    │       │
    │       ▼
    │   Calculate Statistics:
    │   - Class priors
    │   - Feature means
    │   - Feature variances
    │       │
    │       ▼
    │   Trained Model
    │
    └─► Testing Set (38 samples)
            │
            ▼
        GaussianNaiveBayes.predict()
            │
            ▼
        Predictions & Probabilities
```

### Prediction Pipeline

```
New Sample X
    │
    ▼
For each class:
    │
    ├─► Calculate P(class)
    │
    └─► For each feature:
            │
            ▼
        P(feature|class) = Gaussian PDF
            │
            ▼
        log_prob += log(P(feature|class))
    │
    ▼
Select class with max log_prob
    │
    ▼
Predicted Class
```

## Design Patterns Used

### 1. Single Responsibility Principle
- Each class has one clear purpose
- Data loading separated from model training
- Visualization separated from computation

### 2. Dependency Injection
- Classes receive dependencies via constructor
- Example: `IrisVisualizer` receives feature/target names

### 3. Encapsulation
- Internal calculations (like `_calculate_statistics`) are private
- Public API is minimal and clear

### 4. Strategy Pattern
- Different visualization strategies in separate methods
- Easy to add new visualizations

## Key Algorithms

### 1. Stratified Train-Test Split

Ensures each class is proportionally represented in both sets:
```python
train_test_split(X, y, test_size=0.25, stratify=y)
```

**Result:**
- Training: 38 setosa, 37 versicolor, 37 virginica
- Testing: 12 setosa, 13 versicolor, 13 virginica

### 2. Gaussian Probability Calculation

Uses log probabilities to prevent underflow:
```python
log_prob = log(P(class))
for feature in features:
    prob = gaussian_pdf(feature_value, mean, variance)
    log_prob += log(prob + epsilon)
```

### 3. Probability Normalization

Converts log probabilities to probabilities:
```python
# Subtract max for numerical stability
max_log_prob = max(all_log_probs)
probs = exp(log_probs - max_log_prob)
normalized_probs = probs / sum(probs)
```

## Performance Considerations

### 1. Numerical Stability
- Uses log probabilities to avoid underflow
- Adds epsilon to variance and probabilities
- Subtracts max log probability before exp

### 2. Memory Efficiency
- Stores only necessary statistics (not full training data)
- Uses NumPy arrays for efficient computation
- Generates visualizations one at a time

### 3. Code Quality
- All classes under 150 lines
- Clear variable names
- Comprehensive docstrings
- Type hints for clarity

## Testing and Validation

### 1. Correctness Validation
- Compared with sklearn's GaussianNB
- Achieved **identical results** (0 different predictions)
- Maximum probability difference: 0.000000

### 2. Accuracy Metrics
- Training Accuracy: 97.32%
- Testing Accuracy: 92.11%
- Confusion matrix shows strong performance

### 3. Visual Validation
- Histograms show clear feature separation
- Probability tables confirm learned parameters
- Prediction tables demonstrate high confidence

## Extension Points

The architecture makes it easy to:

1. **Add New Visualizations**
   - Add method to `IrisVisualizer` class
   - Call from `main.py`

2. **Try Different Classifiers**
   - Implement same interface (`fit`, `predict`, `score`)
   - Compare using `NaiveBayesComparison`

3. **Use Different Datasets**
   - Modify `IrisDataLoader` to load custom data
   - Ensure same interface (X, y format)

4. **Add More Metrics**
   - Precision, recall, F1-score
   - ROC curves
   - Feature importance

## File Organization

```
src/
├── __init__.py           # Package initialization
├── data_loader.py        # Data management (145 lines)
├── naive_bayes.py        # Classifier implementation (149 lines)
├── visualizer.py         # Visualization utilities (148 lines)
├── sklearn_comparison.py # Comparison tool (147 lines)
├── main.py              # Main analysis script (173 lines)
└── train_model.py       # Simple training script (67 lines)
```

**Total Lines of Code:** ~829 lines
**Classes:** 4
**All classes under 150 lines:** ✓

## Best Practices Demonstrated

1. ✓ Virtual environment for dependency isolation
2. ✓ requirements.txt for reproducibility
3. ✓ Comprehensive documentation
4. ✓ Type hints for clarity
5. ✓ Docstrings for all classes and methods
6. ✓ Clear separation of concerns
7. ✓ Validation against industry standard (sklearn)
8. ✓ High-quality visualizations
9. ✓ CSV output for further analysis
10. ✓ Professional README with embedded images

---

For more information, see:
- [Setup Instructions](setup.md)
- [Usage Guide](usage.md)
- [Main README](../README.md)
