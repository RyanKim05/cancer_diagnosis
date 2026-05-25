# Project III — Cancer Diagnosis with Spark MLLib

## Overview
Binary classification to predict whether a tumor is **Benign (B)** or **Malignant (M)**
using two machine learning algorithms implemented in **Apache Spark MLLib**.

## Dataset
- **File:** `project3_data.csv`

## Algorithms
1. **Random Forest Classifier** — ensemble of decision trees, robust to overfitting
2. **Logistic Regression** — linear probabilistic classifier, strong baseline for binary classification


### Python Packages
```bash
pip install pyspark
```


## How to Run

1. Place `project3_data.csv` in the same directory as `project3.py`.
2. Run the script:

```bash
python3 project3.py
```

## Project Structure
```
project3/
├── project3.py          # Main PySpark ML script
├── project3_data.csv    # Dataset
├── README.md            # This file
└── report.md            # Written report
```

