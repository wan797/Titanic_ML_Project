# Titanic Survival Prediction 🚢

This project predicts passenger survival on the Titanic using **Machine Learning**.  
It uses a **Pipeline + XGBoost + GridSearchCV** to train and evaluate the model.

## Project Structure

Project_Titanic/
├── data/ # dataset (Titanic-Dataset.csv)
├── source/ # source code modules
│ ├── preprocessing.py # data cleaning and missing values handling
│ ├── features.py # feature engineering
│ ├── model.py # pipeline and model training
│ └── visualization.py # plotting metrics and feature importance
├── notebooks/ # Jupyter notebooks for exploration and visualization
│ └── titanic_exploration.ipynb
├── exploration.py # main script to run the project
├── requirements.txt # project dependencies
├── README.md # this file
└── .gitignore # ignored files


## Installation
1. Create and activate a virtual environment (e.g., `env_wan`):
```bash
python -m venv env_wan
# Windows PowerShell
.\env_wan\Scripts\Activate.ps1
# or Windows cmd
ds_env\Scripts\activate.bat

    Install dependencies:

pip install -r requirements.txt

Running the project

Run the main script to preprocess data, train the model, and generate metrics and plots:

python exploration.py

Metrics

The model is evaluated using:

    Accuracy

    Confusion Matrix

    ROC-AUC

    Classification Report

Results

    Model: XGBoost with GridSearchCV

    Feature importance plots generated

    Test accuracy around 0.8+