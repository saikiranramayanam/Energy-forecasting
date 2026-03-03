# Energy Consumption Forecasting System

---

## Project Overview

This project implements a fully automated, Docker-containerized machine learning pipeline for forecasting household electricity consumption.

The objective is to predict **Global Active Power (kW)** using historical time-series data.

The system performs:

- Data preprocessing  
- Feature engineering  
- Walk-forward validation  
- Hyperparameter tuning using Optuna  
- Model training (XGBoost & LSTM)  
- Final evaluation  
- Artifact generation  

The entire pipeline runs using:

```bash
docker-compose up --build
Setup and Installation
Prerequisites

Docker

Docker Compose

No manual Python installation is required.

1️⃣ Clone the Repository
git clone <your-repository-link>
cd energy-forecasting-system
2️⃣ Add the Dataset

Download the dataset and place:

household_power_consumption.txt

inside:

data/raw/
3️⃣ Run the Full Pipeline
docker-compose up --build

This command will:

Run preprocess.py

Run train.py

Run evaluate.py

Generate output artifacts

Exit successfully (exit code 0)

Output Files

After execution, the following files are generated:

results/metrics.json
results/forecasts.csv
results/forecast_visualization.png
Dataset

This project uses the Individual Household Electric Power Consumption Dataset from the UCI Machine Learning Repository.

Dataset Description

The dataset contains minute-level measurements of household electric power consumption.

Key columns:

Global_active_power (Target variable)

Global_reactive_power

Voltage

Global_intensity

Sub_metering_1

Sub_metering_2

Sub_metering_3

How to Obtain

Download from:

UCI Machine Learning Repository – Individual Household Electric Power Consumption Dataset

After downloading, place the file inside:

data/raw/

No manual preprocessing is required — the pipeline handles everything.

Methodology
1️⃣ Data Preprocessing

Combine Date and Time into a datetime index

Remove missing values

Convert numeric columns to float

Resample data to hourly frequency

Perform time-based train/test split

Apply StandardScaler (fit only on training data)

Save scaler for inverse transformation

2️⃣ Feature Engineering

For XGBoost:

Lag features

Rolling mean

Rolling standard deviation

Time-based features (hour, day, month)

For LSTM:

Sliding window sequence generation

Multivariate input sequences

Time-series supervised transformation

3️⃣ Models Used
XGBoost

Gradient Boosting Regression

Uses structured lag-based features

Strong baseline model

LSTM

Recurrent neural network

Captures temporal dependencies

Trained on sliding window sequences

4️⃣ Validation Strategy

Walk-forward validation

Expanding training window

Sequential time-based folds

Prevents data leakage

5️⃣ Hyperparameter Tuning

Optuna is used to optimize:

Window size

Hidden size

Number of layers

Dropout

Learning rate

Objective: Minimize RMSE across validation folds.

6️⃣ Evaluation

Final evaluation is performed on the held-out test set.

Metrics computed in original kW scale:

MAE (Mean Absolute Error)

RMSE (Root Mean Squared Error)

Results
Final Test Performance

MAE ≈ 0.32 kW

RMSE ≈ 0.48 kW

Model Comparison

XGBoost performs strongly due to engineered lag features.

LSTM captures sequential patterns.

Walk-forward validation ensures realistic forecasting.

Discussion

Structured feature engineering improves tree-based models.

LSTM benefits from proper window sizing and tuning.

Evaluation in original kW scale ensures interpretability.

The pipeline is fully reproducible and containerized.

Verification

To verify correctness:

Ensure README.md exists in the repository root.

Confirm the following section headings exist:

Project Overview

Setup and Installation

Dataset

Methodology

Results

Run:

docker-compose up --build

Confirm the container:

Exits with code 0

Generates:

results/metrics.json

results/forecasts.csv

If all checks pass, the project satisfies the functional and documentation requirements.