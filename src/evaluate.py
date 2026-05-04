import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_model, ensure_dir

# Configure plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute regression evaluation metrics.
    
    Metrics:
    - MAE (Mean Absolute Error): Average magnitude of errors
    - MSE (Mean Squared Error): Penalizes larger errors
    - RMSE (Root Mean Squared Error): MSE in original units
    - R2 Score: Proportion of variance explained by the model
    
    Args:
        y_true (np.ndarray): Actual target values.
        y_pred (np.ndarray): Predicted target values.
        
    Returns:
        dict: Dictionary containing all computed metrics.
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2
    }
    
    print("\n" + "=" * 40)
    print("MODEL EVALUATION METRICS")
    print("=" * 40)
    print(f"Mean Absolute Error  (MAE)  : ${mae:,.2f}")
    print(f"Mean Squared Error   (MSE)  : ${mse:,.2f}")
    print(f"Root Mean Squared Error(RMSE): ${rmse:,.2f}")
    print(f"R2 Score                   : {r2:.4f}")
    print("=" * 40)
    
    return metrics


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, output_path: str = None) -> str:
    """
    Generate Actual vs Predicted scatter plot.
    
    A perfect model would have all points on the diagonal line (y=x).
    Points below the line mean under-prediction; above means over-prediction.
    
    Args:
        y_true (np.ndarray): Actual prices.
        y_pred (np.ndarray): Predicted prices.
        output_path (str): Path to save the plot. If None, plot is not saved.
        
    Returns:
        str: Path to saved plot or None.
    """
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', s=50, color='steelblue')
    
    # Perfect prediction line (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction (y=x)')
    
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title('Actual vs Predicted House Prices', fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    
    if output_path:
        ensure_dir(os.path.dirname(output_path))
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[EVAL] Saved Actual vs Predicted plot to {output_path}")
        plt.close()
        return output_path
    else:
        plt.show()
        plt.close()
        return None


def plot_regression_line(y_true: np.ndarray, y_pred: np.ndarray, output_path: str = None) -> str:
    """
    Generate a regression line plot showing the relationship between
    actual and predicted values with a fitted regression line.
    
    Args:
        y_true (np.ndarray): Actual prices.
        y_pred (np.ndarray): Predicted prices.
        output_path (str): Path to save the plot.
        
    Returns:
        str: Path to saved plot or None.
    """
    plt.figure(figsize=(10, 8))
    
    # Sort values for clean regression line visualization
    sorted_indices = np.argsort(y_true)
    y_true_sorted = y_true[sorted_indices]
    y_pred_sorted = y_pred[sorted_indices]
    
    plt.scatter(y_true, y_pred, alpha=0.5, color='steelblue', s=40, label='Data Points')
    
    # Fit and plot regression line through predictions vs actual
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    plt.plot(y_true_sorted, p(y_true_sorted), "r-", lw=2.5, label=f'Regression Line (slope={z[0]:.3f})')
    
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title('Regression Line: Actual vs Predicted', fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    
    if output_path:
        ensure_dir(os.path.dirname(output_path))
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[EVAL] Saved Regression Line plot to {output_path}")
        plt.close()
        return output_path
    else:
        plt.show()
        plt.close()
        return None


def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, output_path: str = None) -> str:
    """
    Generate error distribution histogram.
    
    Residuals = Actual - Predicted.
    A good model should have residuals centered around 0 with a normal distribution.
    
    Args:
        y_true (np.ndarray): Actual prices.
        y_pred (np.ndarray): Predicted prices.
        output_path (str): Path to save the plot.
        
    Returns:
        str: Path to saved plot or None.
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True, bins=30, color='coral', edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    plt.xlabel('Residuals (Actual - Predicted) ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Error Distribution (Residuals)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    
    if output_path:
        ensure_dir(os.path.dirname(output_path))
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"[EVAL] Saved Error Distribution plot to {output_path}")
        plt.close()
        return output_path
    else:
        plt.show()
        plt.close()
        return None


def perform_eda(df: pd.DataFrame, output_dir: str = "notebooks/eda_plots") -> dict:
    """
    Perform Exploratory Data Analysis and generate plots.
    
    Generates:
    1. Scatter plots for each feature vs target
    2. Histograms for each feature
    3. Correlation heatmap
    
    Args:
        df (pd.DataFrame): Cleaned dataset.
        output_dir (str): Directory to save EDA plots.
        
    Returns:
        dict: Paths to generated plot files.
    """
    print("\n[INFO] Starting Exploratory Data Analysis (EDA)...")
    ensure_dir(output_dir)
    plot_paths = {}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != 'price']
    
    # 1. Scatter plots: features vs price
    for col in feature_cols:
        plt.figure(figsize=(8, 6))
        plt.scatter(df[col], df['price'], alpha=0.6, color='teal', edgecolors='k', s=40)
        plt.xlabel(col.capitalize(), fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.title(f'{col.capitalize()} vs Price', fontsize=14, fontweight='bold')
        
        # Add trend line
        z = np.polyfit(df[col].dropna(), df.loc[df[col].notna(), 'price'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[col].min(), df[col].max(), 100)
        plt.plot(x_line, p(x_line), "r--", lw=2, label='Trend')
        plt.legend()
        plt.tight_layout()
        
        path = os.path.join(output_dir, f"scatter_{col}_vs_price.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths[f"scatter_{col}"] = path
        print(f"[EDA] Saved scatter plot: {path}")
    
    # 2. Histograms for all numeric columns
    for col in numeric_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=True, bins=30, color='mediumpurple', edgecolor='black')
        plt.xlabel(col.capitalize(), fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Distribution of {col.capitalize()}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        path = os.path.join(output_dir, f"histogram_{col}.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths[f"hist_{col}"] = path
        print(f"[EDA] Saved histogram: {path}")
    
    # 3. Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr_matrix = df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", 
                linewidths=0.5, square=True, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    path = os.path.join(output_dir, "correlation_heatmap.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    plot_paths["correlation_heatmap"] = path
    print(f"[EDA] Saved correlation heatmap: {path}")
    
    # Insights
    print("\n[EDA INSIGHTS]")
    print("-" * 40)
    corr_with_price = corr_matrix['price'].drop('price').sort_values(ascending=False)
    print("Correlation with Price (strongest to weakest):")
    for feat, corr in corr_with_price.items():
        direction = "positive" if corr > 0 else "negative"
        strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.4 else "weak"
        print(f"  {feat:15s}: {corr:+.4f} ({strength} {direction})")
    print("-" * 40)
    
    print("[INFO] EDA completed.")
    return plot_paths


def interpret_model(model, feature_names: list) -> pd.DataFrame:
    """
    Interpret the Linear Regression model by analyzing coefficients.
    
    Positive coefficients increase predicted price.
    Negative coefficients decrease predicted price.
    Larger absolute values indicate stronger impact.
    
    Args:
        model: Trained LinearRegression model.
        feature_names (list): List of feature names.
        
    Returns:
        pd.DataFrame: DataFrame with features, coefficients, and absolute impact.
    """
    coefs = model.coef_
    intercept = model.intercept_
    
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Abs_Coefficient': np.abs(coefs)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print("\n" + "=" * 50)
    print("MODEL INTERPRETATION")
    print("=" * 50)
    print(f"Intercept (base price): ${intercept:,.2f}")
    print("\nFeature Impact (sorted by absolute importance):")
    for _, row in coef_df.iterrows():
        direction = "INCREASES" if row['Coefficient'] > 0 else "DECREASES"
        print(f"  {row['Feature']:20s}: {row['Coefficient']:>12.2f}  -> {direction} price")
    print("=" * 50)
    
    return coef_df


def evaluate_pipeline(data_path: str = "data/house_prices.csv",
                    model_path: str = "models/linear_regression_model.joblib",
                    scaler_path: str = "models/scaler.joblib",
                    output_dir: str = "notebooks/evaluation") -> dict:
    """
    Complete evaluation pipeline:
    1. Load data and model
    2. Perform EDA
    3. Make predictions
    4. Compute metrics
    5. Generate evaluation plots
    6. Interpret model
    
    Args:
        data_path (str): Path to raw data.
        model_path (str): Path to saved model.
        scaler_path (str): Path to saved scaler.
        output_dir (str): Directory for evaluation outputs.
        
    Returns:
        dict: Results including metrics, plot paths, and coefficient DataFrame.
    """
    from src.data_preprocessing import load_data, clean_data, engineer_features, split_data, scale_features
    
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - EVALUATION PIPELINE")
    print("=" * 60)
    
    # Load and preprocess data
    df_raw = load_data(data_path)
    df_clean = clean_data(df_raw)
    df_engineered = engineer_features(df_clean)
    
    # EDA
    eda_paths = perform_eda(df_engineered, output_dir=os.path.join(output_dir, "eda_plots"))
    
    # Prepare test data (same split as training for consistency)
    X_train, X_test, y_train, y_test, feature_names = split_data(
        df_engineered, target_col='price', test_size=0.2, random_state=42
    )
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)
    
    # Load model
    model = load_model(model_path, method="joblib")
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    
    # Metrics
    metrics = compute_metrics(y_test.values, y_pred)
    
    # Evaluation plots
    eval_plots = {}
    eval_plots['actual_vs_predicted'] = plot_actual_vs_predicted(
        y_test.values, y_pred, output_path=os.path.join(output_dir, "actual_vs_predicted.png")
    )
    eval_plots['regression_line'] = plot_regression_line(
        y_test.values, y_pred, output_path=os.path.join(output_dir, "regression_line.png")
    )
    eval_plots['error_distribution'] = plot_error_distribution(
        y_test.values, y_pred, output_path=os.path.join(output_dir, "error_distribution.png")
    )
    
    # Model interpretation
    coef_df = interpret_model(model, feature_names)
    
    print("\n" + "=" * 60)
    print("EVALUATION PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    
    return {
        "metrics": metrics,
        "eda_paths": eda_paths,
        "eval_plots": eval_plots,
        "coefficients": coef_df
    }


if __name__ == "__main__":
    evaluate_pipeline()
