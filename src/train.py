import os
import sys
import numpy as np
from sklearn.linear_model import LinearRegression

# Add project root to path for importing src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_data, clean_data, engineer_features, split_data, scale_features
from src.utils import save_model, save_scaler, ensure_dir


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """
    Train a Linear Regression model on the training data.
    
    Args:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training target values.
        
    Returns:
        LinearRegression: Fitted linear regression model.
    """
    print("\n[INFO] Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("[INFO] Model training completed.")
    
    # Print model coefficients for interpretation
    print(f"[INFO] Model intercept: {model.intercept_:.2f}")
    print(f"[INFO] Model coefficients: {model.coef_}")
    
    return model


def run_training_pipeline(data_path: str = "data/house_prices.csv",
                          model_dir: str = "models",
                          test_size: float = 0.2,
                          random_state: int = 42) -> dict:
    """
    Execute the full training pipeline:
    1. Load data
    2. Clean data
    3. Engineer features
    4. Split data
    5. Scale features
    6. Train model
    7. Save model and scaler
    
    Args:
        data_path (str): Path to the raw CSV dataset.
        model_dir (str): Directory to save model artifacts.
        test_size (float): Test split proportion.
        random_state (int): Reproducibility seed.
        
    Returns:
        dict: Dictionary containing model, scaler, test data, and feature names.
    """
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 1: Load data
    df_raw = load_data(data_path)
    
    # Step 2: Clean data
    df_clean = clean_data(df_raw)
    
    # Step 3: Engineer features
    df_engineered = engineer_features(df_clean)
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test, feature_names = split_data(
        df_engineered, target_col='price', test_size=test_size, random_state=random_state
    )
    
    # Step 5: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Step 6: Train model
    model = train_model(X_train_scaled, y_train)
    
    # Step 7: Save artifacts
    ensure_dir(model_dir)
    
    model_path = os.path.join(model_dir, "linear_regression_model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    feature_names_path = os.path.join(model_dir, "feature_names.joblib")
    
    save_model(model, model_path, method="joblib")
    save_scaler(scaler, scaler_path)
    save_model(feature_names, feature_names_path, method="joblib")
    
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    
    return {
        "model": model,
        "scaler": scaler,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "feature_names": feature_names
    }


if __name__ == "__main__":
    # Run the full training pipeline
    artifacts = run_training_pipeline()
