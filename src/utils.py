import os
import pickle
import joblib
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def ensure_dir(path: str) -> str:
    """
    Ensure that a directory exists. Create it if it does not.
    
    Args:
        path (str): Directory path to ensure.
        
    Returns:
        str: The directory path.
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def save_model(model, filepath: str, method: str = "joblib") -> None:
    """
    Save a trained model to disk using joblib or pickle.
    
    Args:
        model: Trained model object.
        filepath (str): Destination file path.
        method (str): Serialization method - 'joblib' or 'pickle'.
    """
    ensure_dir(os.path.dirname(filepath))
    
    if method == "joblib":
        joblib.dump(model, filepath)
    else:
        with open(filepath, "wb") as f:
            pickle.dump(model, f)
    
    logging.info(f"[UTILS] Model saved to {filepath} using {method}")


def load_model(filepath: str, method: str = "joblib"):
    """
    Load a trained model from disk.
    
    Args:
        filepath (str): Path to the saved model file.
        method (str): Serialization method - 'joblib' or 'pickle'.
        
    Returns:
        The loaded model object.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"[UTILS] Model file not found: {filepath}")
    
    if method == "joblib":
        model = joblib.load(filepath)
    else:
        with open(filepath, "rb") as f:
            model = pickle.load(f)
    
    logging.info(f"[UTILS] Model loaded from {filepath} using {method}")
    return model


def save_scaler(scaler, filepath: str) -> None:
    """
    Save a fitted scaler to disk.
    
    Args:
        scaler: Fitted scaler object.
        filepath (str): Destination file path.
    """
    ensure_dir(os.path.dirname(filepath))
    joblib.dump(scaler, filepath)
    logging.info(f"[UTILS] Scaler saved to {filepath}")


def load_scaler(filepath: str):
    """
    Load a fitted scaler from disk.
    
    Args:
        filepath (str): Path to the saved scaler file.
        
    Returns:
        The loaded scaler object.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"[UTILS] Scaler file not found: {filepath}")
    
    scaler = joblib.load(filepath)
    logging.info(f"[UTILS] Scaler loaded from {filepath}")
    return scaler


def validate_input(data: dict, required_fields: list) -> tuple:
    """
    Validate that all required fields are present and are numeric.
    
    Args:
        data (dict): Input dictionary.
        required_fields (list): List of required field names.
        
    Returns:
        tuple: (is_valid: bool, message: str)
    """
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: '{field}'"
        
        value = data[field]
        if not isinstance(value, (int, float)):
            return False, f"Field '{field}' must be numeric. Got: {type(value).__name__}"
        
        if value < 0:
            return False, f"Field '{field}' must be non-negative. Got: {value}"
    
    return True, "Validation passed"


if __name__ == "__main__":
    # Example usage test
    ensure_dir("models")
    print("[UTILS] Utility functions ready.")
