# Moobs — Sales Forecasting

## Project Overview

Moobs is a machine learning project designed to forecast weekly sales for individual retail stores.

The project implements an end-to-end forecasting pipeline, covering data preparation, feature engineering, temporal model evaluation, final model training, prediction, and REST API deployment.

It supports four forecasting horizons: **1, 2, 4, and 12 weeks ahead**.

## Business Problem

Accurate sales forecasting helps retailers anticipate demand, improve inventory management, and support operational planning.

This project explores how machine learning models can use historical sales and store-related information to generate forecasts for multiple retail stores and different time horizons.

## Dataset

This public repository uses a **fully synthetic demonstration dataset** created specifically for this project.

It contains no client data or confidential business information.

Dataset characteristics:

- **14,490 observations**
- **138 fictitious stores**
- **14 features**
- **Weekly frequency**
- **January 2023 to December 2024**

The dataset includes weekly sales, store identifiers, demographic indicators, and other explanatory variables.

The synthetic dataset can be regenerated using:

```bash
python scripts/generate_demo_data.py
```

## Forecasting Horizons

The pipeline generates forecasts for four horizons:

- 1 week ahead
- 2 weeks ahead
- 4 weeks ahead
- 12 weeks ahead

A separate model configuration is selected for each forecasting horizon.

## Methodology

The project follows a structured machine learning workflow:

1. **Data preparation** — loading, cleaning, and validating the dataset.
2. **Feature engineering** — creating historical sales features, including lagged values and rolling statistics, as well as store-related demographic features.
3. **Temporal validation** — evaluating models using chronological backtesting windows to respect the time dimension of the data.
4. **Model comparison** — comparing several regression algorithms against a naive forecasting baseline.
5. **Model selection** — selecting the best-performing configuration for each forecasting horizon.
6. **Final training** — training the selected models using the available historical data.
7. **Prediction** — generating forecasts for individual stores.
8. **API development** — exposing predictions through a REST API built with FastAPI.
9. **Containerization** — packaging the application using Docker.

The evaluated algorithms include:

- Linear Regression
- Random Forest
- HistGradientBoosting
- XGBoost

The feature sets combine historical sales information (lagged values and rolling statistics) and store-related demographic information.

## Backtesting

The project includes a time-based backtesting framework.

Models are evaluated over chronological training and testing windows. Training data is restricted to observations available before each test period, preventing future information from leaking into model training.

Multiple feature sets and regression algorithms are compared against a naive baseline that predicts the last observed sales value.

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The public repository contains a synthetic dataset. Any performance results presented for this version must therefore be interpreted as demonstration results, not as results obtained from proprietary retail data.

## API

The project includes a REST API developed with **FastAPI**.

### Prediction Endpoint

`POST /predict`

Example request:

```json
{
  "store_id": "DEMO001",
  "horizon": 4
}
```

Supported forecasting horizons: `1`, `2`, `4`, and `12` weeks.

Example response:

```json
{
  "store_id": "DEMO001",
  "horizon": 4,
  "last_observed_date": "2024-12-30",
  "forecast_date": "2025-01-27",
  "predicted_sales": 264.73
}
```

The API handles invalid forecasting horizons, unknown stores, insufficient prediction data, and unexpected internal errors.

### Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set the Python source path and enable demonstration mode:

```bash
export PYTHONPATH=src
export MOOBS_DEMO=true
```

Start the API:

```bash
uvicorn moobs.api:app --reload
```

The API is then available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The demonstration dataset and corresponding trained models must be available locally.

## Docker

The application can be packaged and run inside a Docker container.

### Build the image

```bash
docker build -t moobs-api-demo .
```

### Run the container

```bash
docker run --rm -p 8000:8000 moobs-api-demo
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

The Docker demonstration image is designed to use the synthetic dataset and demonstration models only.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- FastAPI
- Pydantic
- Docker
- GitHub Actions
- GitHub Container Registry (GHCR)
- pytest

## Project Status

Implemented:

- Data preparation and feature engineering
- Temporal backtesting and model comparison
- Final model training for four forecasting horizons
- Prediction workflow
- FastAPI REST API
- Docker containerization
- Local API and Docker testing

The public version uses an independent synthetic dataset to demonstrate the complete forecasting pipeline.

## Repository Structure

```text
moobs-sales-forecast/
│
├── data/
│   └── demo/
│       └── sales_demo.csv
│
├── scripts/
│   └── generate_demo_data.py
│
├── src/
│   └── moobs/
│       ├── api.py
│       ├── data.py
│       ├── features.py
│       ├── final_train.py
│       ├── predict.py
│       └── validation.py
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Confidentiality

This repository is a public demonstration of the Moobs sales forecasting pipeline.

All data included in this repository are synthetic. No proprietary datasets, client information, or confidential model artefacts are distributed.

## Author

Developed as a machine learning portfolio project.
