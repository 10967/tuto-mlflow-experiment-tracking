# MLflow – Experiment Tracking & Model Management

## Overview

This repository contains a hands-on introduction to **MLflow**, an open-source platform for managing the machine learning lifecycle.

The project demonstrates how to track machine learning experiments, log parameters and evaluation metrics, save trained models, and manage model versions using the MLflow Model Registry.

A Random Forest classifier trained on the Iris dataset is used as a practical example.

## Objectives

- Understand MLflow's role in the Machine Learning lifecycle.
- Track experiments and compare different training runs.
- Log model parameters and evaluation metrics.
- Save and manage trained models.
- Register models and manage their versions.
- Explore MLflow's tracking interface.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Implementation |
| MLflow | Experiment tracking and model management |
| Scikit-learn | Machine Learning model |
| Pandas / NumPy | Data manipulation |
| Iris Dataset | Classification dataset |

## Project Structure

```text
TP_MLflow/
│
├── atelier_mlflow.py       # Model training and MLflow experiment tracking
├── utils_mlflow.py         # MLflow utility functions and model management
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── .gitignore              # Excluded files and directories
```

## Features Implemented

### 1. Experiment Tracking

MLflow is used to organize and track machine learning experiments.

Each run records:
- Model parameters.
- Evaluation metrics.
- Trained model artifacts.
- Experiment information.

### 2. Model Training

A Random Forest classifier from Scikit-learn is trained on the Iris dataset.

The workflow includes:
1. Loading the dataset.
2. Splitting data into training and testing sets.
3. Training the classifier.
4. Evaluating model performance.

### 3. Model Logging

The trained model and its associated information are logged with MLflow, making experiments easier to reproduce and compare.

### 4. Model Registry

The project uses the MLflow Model Registry to register the trained classifier and manage different model versions under the name:

`ClassifieurIris`

This allows successive training runs to generate new versions of the registered model.

## Installation and Execution

### Prerequisites

- Python 3.10 or later (use a version compatible with the installed MLflow and Scikit-learn releases).
- pip

### 1. Clone the repository

```bash
git clone https://github.com/10967/tuto-mlflow-experiment-tracking.git
cd tuto-mlflow-experiment-tracking
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the training script

```bash
python atelier_mlflow.py
```

### 5. Launch the MLflow UI

```bash
mlflow ui
```

Open the following address in your browser:

`http://127.0.0.1:5000`

You can explore recorded experiments, compare runs, inspect metrics and parameters, and browse model artifacts.

## Key Concepts Learned

- Experiment Tracking
- Parameter and Metric Logging
- Model Serialization
- Model Registry
- Model Versioning
- Reproducibility in Machine Learning workflows

## Scope

This repository is an educational implementation developed as part of an introduction to MLOps and MLflow. It focuses on understanding the fundamental mechanisms of experiment tracking and model lifecycle management.

---

**Author:** Malak Arhnouch  
**Field:** Data Science & AI Engineering  
**Topic:** MLOps – MLflow
