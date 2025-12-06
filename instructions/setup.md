# Setup Instructions

This guide will help you set up the Iris Classification with Naive Bayes project on your local machine.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (optional, for cloning)

## Step-by-Step Setup

### 1. Navigate to Project Directory

```bash
cd L-21-IrusClassificationWithBayes
```

### 2. Create Virtual Environment

Creating a virtual environment ensures dependencies are isolated from your system Python.

**On Windows:**
```bash
python -m venv venv
```

**On Linux/Mac:**
```bash
python3 -m venv venv
```

### 3. Activate Virtual Environment

**On Windows:**
```bash
venv\Scripts\activate
```

**On Linux/Mac:**
```bash
source venv/bin/activate
```

You should see `(venv)` appear in your command prompt, indicating the virtual environment is active.

### 4. Install Required Packages

```bash
pip install -r requirements.txt
```

This will install all necessary dependencies:
- numpy - For numerical computations
- pandas - For data manipulation
- matplotlib - For plotting
- scikit-learn - For dataset and comparison
- seaborn - For enhanced visualizations

### 5. Verify Installation

Check that all packages are installed correctly:

```bash
pip list
```

You should see:
- numpy
- pandas
- matplotlib
- scikit-learn
- seaborn
- and their dependencies

### 6. Test the Installation

Run a quick test to ensure everything works:

```bash
cd src
python -c "import numpy, pandas, matplotlib, sklearn, seaborn; print('All packages imported successfully!')"
```

If you see "All packages imported successfully!", you're ready to go!

## Troubleshooting

### Virtual Environment Not Activating

**Windows:** Make sure you're running PowerShell or Command Prompt with appropriate permissions.

**Linux/Mac:** Ensure you have execute permissions:
```bash
chmod +x venv/bin/activate
```

### Package Installation Errors

If you encounter errors during `pip install`:

1. **Upgrade pip:**
   ```bash
   python -m pip install --upgrade pip
   ```

2. **Install packages individually:**
   ```bash
   pip install numpy
   pip install pandas
   pip install matplotlib
   pip install scikit-learn
   pip install seaborn
   ```

### Import Errors

If you get import errors when running scripts:
- Make sure your virtual environment is activated (you should see `(venv)` in your prompt)
- Verify all packages are installed: `pip list`
- Try reinstalling the problematic package

## Directory Structure Check

After setup, verify your directory structure looks like this:

```
L-21-IrusClassificationWithBayes/
├── venv/                  # ✓ Virtual environment created
├── data/                  # ✓ Contains dataset files
├── results/               # ✓ Will contain visualizations
├── src/                   # ✓ Source code
├── instructions/          # ✓ Documentation
├── README.md
├── requirements.txt
└── .gitignore
```

## Next Steps

Once setup is complete, proceed to:
- [Usage Guide](usage.md) - Learn how to run the project
- [Architecture Documentation](architecture.md) - Understand the code structure

## Deactivating Virtual Environment

When you're done working on the project:

```bash
deactivate
```

This will return you to your system's default Python environment.
