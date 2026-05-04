import os
import sys
import logging
from flask import Flask, request, jsonify

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_model, load_scaler, validate_input

# Initialize Flask application
app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
app.logger.setLevel(logging.INFO)

# Global variables for model artifacts
MODEL = None
SCALER = None
FEATURE_NAMES = None
MODEL_PATH = "models/linear_regression_model.joblib"
SCALER_PATH = "models/scaler.joblib"
FEATURE_NAMES_PATH = "models/feature_names.joblib"


def initialize_model():
    """
    Load the trained model, scaler, and feature names at application startup.
    This ensures the model is available for all prediction requests.
    """
    global MODEL, SCALER, FEATURE_NAMES
    
    try:
        app.logger.info("[INIT] Loading model artifacts...")
        MODEL = load_model(MODEL_PATH, method="joblib")
        SCALER = load_scaler(SCALER_PATH)
        FEATURE_NAMES = load_model(FEATURE_NAMES_PATH, method="joblib")
        app.logger.info("[INIT] Model artifacts loaded successfully.")
    except FileNotFoundError as e:
        app.logger.error(f"[INIT] Failed to load model artifacts: {e}")
        raise e


@app.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint to verify the API is running.
    
    Returns:
        JSON: {"status": "running"}
    """
    app.logger.info("[API] Health check requested.")
    return jsonify({"status": "running"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint to return house price based on input features.
    
    Expected JSON Input:
    {
        "area": number (sq ft),
        "rooms": number (count),
        "amenities": number (score 0-10)
    }
    
    Returns:
        JSON: {"predicted_price": number} or error message.
    """
    app.logger.info("[API] Prediction request received.")
    
    # Parse JSON payload
    data = request.get_json(force=True, silent=True)
    
    if data is None:
        app.logger.warning("[API] Invalid or missing JSON payload.")
        return jsonify({"error": "Invalid or missing JSON payload."}), 400
    
    # Validate required fields
    required_fields = ["area", "rooms", "amenities"]
    is_valid, message = validate_input(data, required_fields)
    
    if not is_valid:
        app.logger.warning(f"[API] Validation failed: {message}")
        return jsonify({"error": message}), 400
    
    try:
        # Extract and convert inputs
        area = float(data["area"])
        rooms = float(data["rooms"])
        amenities = float(data["amenities"])
        
        # Build feature vector
        # Note: Our dataset also includes 'area_per_room' as engineered feature.
        # We compute it dynamically to match training pipeline.
        area_per_room = area / rooms if rooms > 0 else area
        
        # Construct input array matching feature order from training
        # Order: ['area', 'rooms', 'amenities', 'area_per_room']
        input_features = [[area, rooms, amenities, area_per_room]]
        
        # Scale features using the loaded scaler
        input_scaled = SCALER.transform(input_features)
        
        # Make prediction
        predicted_price = MODEL.predict(input_scaled)[0]
        
        # Ensure non-negative prediction
        predicted_price = max(0.0, predicted_price)
        
        app.logger.info(
            f"[API] Prediction successful: area={area}, rooms={rooms}, "
            f"amenities={amenities} -> price={predicted_price:.2f}"
        )
        
        return jsonify({"predicted_price": round(predicted_price, 2)}), 200
        
    except Exception as e:
        app.logger.error(f"[API] Prediction error: {str(e)}")
        return jsonify({"error": f"Internal prediction error: {str(e)}"}), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors gracefully."""
    app.logger.warning(f"[API] 404 error: {request.url}")
    return jsonify({"error": "Endpoint not found. Available: GET /health, POST /predict"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors gracefully."""
    app.logger.error(f"[API] 500 error: {str(error)}")
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    # Load model before starting server
    initialize_model()
    
    # Run Flask development server
    # Use host='0.0.0.0' to make accessible on network
    print("[SERVER] Starting Flask API server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
