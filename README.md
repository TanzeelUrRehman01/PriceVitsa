# House Price Prediction System

A complete, production-ready end-to-end machine learning system that predicts house prices using Linear Regression. The system includes a full data pipeline, exploratory data analysis (EDA), model training, evaluation, a Flask REST API, and an interactive Streamlit web application.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Features](#features)
3. [Installation & Local Setup](#installation--local-setup)
4. [Running Training](#running-training)
5. [Running Flask API](#running-flask-api)
6. [Running Streamlit App](#running-streamlit-app)
7. [API Documentation](#api-documentation)
8. [GitHub Setup](#github-setup)
9. [Tech Stack](#tech-stack)

---

## Project Structure

```
project/
│
├── data/
│   └── house_prices.csv          # Dataset
│
├── models/
│   ├── linear_regression_model.joblib
│   ├── scaler.joblib
│   └── feature_names.joblib
│
├── notebooks/
│   ├── eda_plots/                # EDA visualizations
│   │   ├── scatter_area_vs_price.png
│   │   ├── scatter_rooms_vs_price.png
│   │   ├── scatter_amenities_vs_price.png
│   │   ├── histogram_area.png
│   │   ├── histogram_rooms.png
│   │   ├── histogram_amenities.png
│   │   ├── histogram_price.png
│   │   └── correlation_heatmap.png
│   └── evaluation/              # Evaluation plots
│       ├── actual_vs_predicted.png
│       ├── regression_line.png
│       └── error_distribution.png
│
├── src/
│   ├── data_preprocessing.py    # Data loading, cleaning, feature engineering, scaling
│   ├── train.py                 # Model training pipeline
│   ├── evaluate.py              # EDA, metrics, plots, interpretation
│   └── utils.py                 # Helper functions (save/load model, validation)
│
├── app.py                       # Flask REST API
├── streamlit_app.py             # Streamlit interactive web UI
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore rules
```

---

## Features

- **Data Pipeline**: Load CSV, handle missing values, remove duplicates, feature engineering, StandardScaler
- **EDA**: Scatter plots, histograms, correlation heatmap with insights
- **Modeling**: Linear Regression with reproducible train/test split (random_state=42)
- **Evaluation**: MAE, MSE, RMSE, R2 Score + Actual vs Predicted, Regression Line, Error Distribution plots
- **Model Interpretation**: Coefficient analysis with feature impact explanation
- **Flask API**: REST endpoints for health check and price prediction
- **Streamlit UI**: Real-time prediction with sliders, EDA display, model evaluation dashboard
- **Production Ready**: Error handling, logging, input validation, modular code structure

---

## Installation & Local Setup

### Step 1: Clone or Create Project Directory

```bash
mkdir house-price-prediction
cd house-price-prediction
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Dataset

Ensure `data/house_prices.csv` exists. The system comes with a sample dataset of 500+ house records.

---

## Running Training

Train the model and generate all artifacts:

```bash
python src/train.py
```

This will:
1. Load and clean the dataset
2. Engineer features (e.g., `area_per_room`)
3. Split into train/test sets
4. Scale features with StandardScaler
5. Train a Linear Regression model
6. Save model, scaler, and feature names to `models/`

**Expected output:**
```
[INFO] Data loaded successfully from data/house_prices.csv
[INFO] Shape: (510, 4)
...
[INFO] Model training completed.
...
TRAINING PIPELINE COMPLETED SUCCESSFULLY
```

---

## Running Evaluation & EDA

Generate evaluation metrics and all visualizations:

```bash
python src/evaluate.py
```

This will:
1. Perform EDA and save plots to `notebooks/eda_plots/`
2. Compute MAE, MSE, RMSE, R2 Score
3. Generate Actual vs Predicted, Regression Line, Error Distribution plots
4. Display model coefficients and interpretation

---

## Running Flask API

Start the Flask REST API server:

```bash
python app.py
```

The server will start on `http://127.0.0.1:5000`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Predict house price |

### Example Requests

**Health Check:**
```bash
curl http://127.0.0.1:5000/health
```

**Response:**
```json
{"status": "running"}
```

**Prediction:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": 2000, "rooms": 4, "amenities": 6}'
```

**Response:**
```json
{"predicted_price": 365420.50}
```

---

## Running Streamlit App

Launch the interactive web interface:

```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

### App Sections

1. **Predict Price**: Real-time prediction with sliders for area, rooms, and amenities
2. **EDA**: Dataset overview, correlation heatmap, scatter plots, histograms
3. **Model Evaluation**: Performance metrics, coefficient analysis, diagnostic plots

---
## Visuals
#Dashboard
<img width="1366" height="1169" alt="Dashboard" src="https://github.com/user-attachments/assets/c05c1998-ce4b-4176-8564-ec6288f50e12" />
#Analysis
<img width="1353" height="607" alt="Analysis" src="https://github.com/user-attachments/assets/a28f28a1-eb7a-424c-b30f-a164bce25322" />
#Model Evaluation
<img width="1366" height="3238" alt="Model_Evaluation" src="https://github.com/user-attachments/assets/f7e6b912-4777-4753-a3fe-248acda0ff35" />
#EDA
<img width="1366" height="8214" alt="EDA" src="https://github.com/user-attachments/assets/a4d95567-207b-4fe5-877e-e82b7b491335" />

## API Documentation

### POST /predict

Predicts house price based on input features.

**Request Body:**
```json
{
  "area": number,       // Living area in square feet (e.g., 1500)
  "rooms": number,      // Number of rooms (e.g., 3)
  "amenities": number   // Amenity score 0-10 (e.g., 5)
}
```

**Success Response (200):**
```json
{
  "predicted_price": 345678.90
}
```

**Error Response (400):**
```json
{
  "error": "Missing required field: 'area'"
}
```

**Error Response (500):**
```json
{
  "error": "Internal prediction error: ..."
}
```


---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.8+ |
| ML Library | scikit-learn |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| API Framework | Flask |
| Web UI | Streamlit |
| Serialization | joblib |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Ensure virtual environment is activated and `pip install -r requirements.txt` was run |
| `FileNotFoundError: Model file not found` | Run `python src/train.py` first to generate model artifacts |
| Port 5000 already in use | Kill existing process or change port in `app.py` |
| Port 8501 already in use | Run `streamlit run streamlit_app.py --server.port 8502` |

---

## License

This project is open-source.

---

## Author

Tanzeel Ur Rehman
