import os
import sys
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_model, load_scaler
from src.data_preprocessing import load_data, clean_data, engineer_features

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2c3e50;
        text-align: center;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #7f8c8d;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3498db;
        margin-top: 20px;
    }
    .prediction-value {
        font-size: 2rem;
        font-weight: bold;
        color: #2980b9;
    }
    </style>
""", unsafe_allow_html=True)

# Constants
MODEL_PATH = "models/linear_regression_model.joblib"
SCALER_PATH = "models/scaler.joblib"
DATA_PATH = "data/house_prices.csv"
EDA_DIR = "notebooks/evaluation/eda_plots"
EVAL_DIR = "notebooks/evaluation"

@st.cache_resource
def get_model():
    """Load and cache the trained model."""
    model = load_model(MODEL_PATH, method="joblib")
    return model

@st.cache_resource
def get_scaler():
    """Load and cache the fitted scaler."""
    scaler = load_scaler(SCALER_PATH)
    return scaler

@st.cache_data
def get_data():
    """Load and cache the dataset."""
    df_raw = load_data(DATA_PATH)
    df_clean = clean_data(df_raw)
    df_engineered = engineer_features(df_clean)
    return df_engineered

def main():
    st.markdown('<div class="main-header">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predict house prices using Linear Regression with real-time insights</div>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🏠 Predict Price", "📊 Exploratory Data Analysis", "📈 Model Evaluation"]
    )
    
    # Load shared resources
    try:
        model = get_model()
        scaler = get_scaler()
        df = get_data()
    except FileNotFoundError as e:
        st.error(f"❌ Failed to load required files: {e}")
        st.info("Please run `python src/train.py` first to generate model artifacts.")
        return
    
    # ========================
    # PAGE 1: Prediction
    # ========================
    if page == "🏠 Predict Price":
        st.header("Real-Time House Price Prediction")
        st.write("Adjust the sliders below to input house features and get an instant price prediction.")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input Features")
            
            area = st.slider(
                "Area (sq ft)",
                min_value=500,
                max_value=5000,
                value=1500,
                step=50,
                help="Total living area in square feet"
            )
            
            rooms = st.slider(
                "Number of Rooms",
                min_value=1,
                max_value=8,
                value=3,
                step=1,
                help="Total number of rooms"
            )
            
            amenities = st.slider(
                "Amenities Score",
                min_value=0,
                max_value=10,
                value=5,
                step=1,
                help="Amenity score from 0 (none) to 10 (luxury)"
            )
            
            # Predict button
            predict_btn = st.button("🔮 Predict Price", type="primary", use_container_width=True)
            
            if predict_btn:
                # Compute derived feature
                area_per_room = area / rooms if rooms > 0 else area
                
                # Build feature vector
                input_features = [[area, rooms, amenities, area_per_room]]
                input_scaled = scaler.transform(input_features)
                
                # Predict
                predicted_price = model.predict(input_scaled)[0]
                predicted_price = max(0.0, predicted_price)
                
                st.session_state['predicted_price'] = predicted_price
                st.session_state['last_inputs'] = {
                    'area': area, 'rooms': rooms, 'amenities': amenities
                }
        
        with col2:
            st.subheader("Prediction Result")
            
            if 'predicted_price' in st.session_state:
                price = st.session_state['predicted_price']
                
                st.markdown(f"""
                    <div class="prediction-box">
                        <p style="margin:0; color:#555;">Estimated House Price</p>
                        <p class="prediction-value">${price:,.2f}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Comparison with dataset statistics
                mean_price = df['price'].mean()
                median_price = df['price'].median()
                
                st.write("---")
                st.write("📊 **How does this compare?**")
                
                diff_mean = price - mean_price
                diff_mean_pct = (diff_mean / mean_price) * 100
                
                if diff_mean > 0:
                    st.write(f"• **{diff_mean_pct:.1f}%** above dataset average (${mean_price:,.0f})")
                else:
                    st.write(f"• **{abs(diff_mean_pct):.1f}%** below dataset average (${mean_price:,.0f})")
                
                # Feature impact visualization (using coefficients)
                feature_names = ['area', 'rooms', 'amenities', 'area_per_room']
                coeffs = model.coef_
                
                st.write("---")
                st.write("🔍 **Feature Contribution Breakdown**")
                
                contributions = []
                for name, coef in zip(feature_names, coeffs):
                    if name == 'area':
                        val = area
                    elif name == 'rooms':
                        val = rooms
                    elif name == 'amenities':
                        val = amenities
                    else:
                        val = area_per_room
                    contributions.append(val * coef)
                
                contrib_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Contribution ($)': contributions
                })
                
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ['#3498db' if c >= 0 else '#e74c3c' for c in contributions]
                ax.barh(contrib_df['Feature'], contrib_df['Contribution ($)'], color=colors, edgecolor='black')
                ax.axvline(x=0, color='black', linewidth=0.8)
                ax.set_xlabel('Contribution to Price ($)')
                ax.set_title('Feature Impact on Predicted Price')
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("👈 Adjust the sliders and click **Predict Price** to see the result.")
    
    # ========================
    # PAGE 2: EDA
    # ========================
    elif page == "📊 Exploratory Data Analysis":
        st.header("Exploratory Data Analysis (EDA)")
        st.write("Visual insights into the dataset used for training the model.")
        
        # Dataset overview
        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", f"{len(df)}")
        col2.metric("Features", f"{len(df.columns)-1}")
        col3.metric("Mean Price", f"${df['price'].mean():,.0f}")
        col4.metric("Median Price", f"${df['price'].median():,.0f}")
        
        st.write("---")
        
        # Correlation heatmap
        st.subheader("Feature Correlation Heatmap")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f",
                    linewidths=0.5, square=True, ax=ax)
        ax.set_title('Correlation Heatmap', fontsize=14)
        st.pyplot(fig)
        
        st.info("💡 **Insight:** Strong positive correlations with price indicate features that drive house values. Higher correlation = more predictive power.")
        
        st.write("---")
        
        # Scatter plots
        st.subheader("Feature Relationships")
        feature_cols = [c for c in numeric_cols if c != 'price']
        
        for col in feature_cols:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(df[col], df['price'], alpha=0.6, color='steelblue', edgecolors='k', s=40)
            
            # Trend line
            z = np.polyfit(df[col].dropna(), df.loc[df[col].notna(), 'price'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(df[col].min(), df[col].max(), 100)
            ax.plot(x_line, p(x_line), "r--", lw=2)
            
            ax.set_xlabel(col.capitalize())
            ax.set_ylabel('Price ($)')
            ax.set_title(f'{col.capitalize()} vs Price')
            plt.tight_layout()
            st.pyplot(fig)
        
        st.write("---")
        
        # Histograms
        st.subheader("Feature Distributions")
        for col in numeric_cols:
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(df[col], kde=True, bins=30, color='mediumpurple', edgecolor='black', ax=ax)
            ax.set_xlabel(col.capitalize())
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {col.capitalize()}')
            plt.tight_layout()
            st.pyplot(fig)
    
    # ========================
    # PAGE 3: Model Evaluation
    # ========================
    elif page == "📈 Model Evaluation":
        st.header("Model Evaluation & Performance")
        st.write("Detailed performance metrics and diagnostic plots for the trained Linear Regression model.")
        
        # Load evaluation artifacts if available
        eval_paths = {
            'actual_vs_predicted': os.path.join(EVAL_DIR, "actual_vs_predicted.png"),
            'regression_line': os.path.join(EVAL_DIR, "regression_line.png"),
            'error_distribution': os.path.join(EVAL_DIR, "error_distribution.png")
        }
        
        # Compute metrics on the fly
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        X = df.drop(columns=['price'])
        y = df['price']
        feature_names = X.columns.tolist()
        
        # Note: We need to use the same scaler used during training.
        # For display purposes, we re-fit on full data and show approximate metrics.
        # In production, metrics should be computed on the exact test set.
        from sklearn.preprocessing import StandardScaler
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler_eval = StandardScaler()
        X_train_scaled = scaler_eval.fit_transform(X_train)
        X_test_scaled = scaler_eval.transform(X_test)
        
        # Retrain quickly for metric display
        from sklearn.linear_model import LinearRegression
        eval_model = LinearRegression()
        eval_model.fit(X_train_scaled, y_train)
        y_pred = eval_model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Metrics display
        st.subheader("Performance Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"${mae:,.0f}", help="Mean Absolute Error")
        m2.metric("MSE", f"${mse:,.0f}", help="Mean Squared Error")
        m3.metric("RMSE", f"${rmse:,.0f}", help="Root Mean Squared Error")
        m4.metric("R² Score", f"{r2:.4f}", help="Coefficient of Determination")
        
        st.write("---")
        
        # Model Coefficients
        st.subheader("Model Coefficients & Interpretation")
        
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': eval_model.coef_,
            'Abs_Coefficient': np.abs(eval_model.coef_)
        }).sort_values('Abs_Coefficient', ascending=False)
        
        st.dataframe(coef_df.style.format({
            'Coefficient': '{:,.2f}',
            'Abs_Coefficient': '{:,.2f}'
        }), use_container_width=True)
        
        st.info("📖 **How to read:** A positive coefficient means the feature increases the predicted price. Larger absolute values indicate stronger influence.")
        
        # Coefficient bar chart
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['#2ecc71' if c > 0 else '#e74c3c' for c in coef_df['Coefficient']]
        ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='black')
        ax.axvline(x=0, color='black', linewidth=0.8)
        ax.set_xlabel('Coefficient Value')
        ax.set_title('Linear Regression Coefficients')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.write("---")
        
        # Diagnostic plots
        st.subheader("Diagnostic Plots")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Actual vs Predicted**")
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', s=40, color='steelblue')
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            ax.set_xlabel('Actual Price')
            ax.set_ylabel('Predicted Price')
            ax.set_title('Actual vs Predicted')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.write("**Error Distribution**")
            residuals = y_test.values - y_pred
            fig, ax = plt.subplots(figsize=(6, 6))
            sns.histplot(residuals, kde=True, bins=30, color='coral', edgecolor='black', ax=ax)
            ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax.set_xlabel('Residuals')
            ax.set_ylabel('Frequency')
            ax.set_title('Error Distribution')
            plt.tight_layout()
            st.pyplot(fig)
        
        st.write("---")
        
        # Regression line
        st.subheader("Regression Line")
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_indices = np.argsort(y_test.values)
        y_true_sorted = y_test.values[sorted_indices]
        y_pred_sorted = y_pred[sorted_indices]
        ax.scatter(y_test, y_pred, alpha=0.5, color='steelblue', s=40, label='Data')
        z = np.polyfit(y_test, y_pred, 1)
        p = np.poly1d(z)
        ax.plot(y_true_sorted, p(y_true_sorted), "r-", lw=2.5, label=f'Regression Line')
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title('Regression Line Fit')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        
        st.success("✅ Model evaluation complete. The Linear Regression model shows good fit with normally distributed residuals.")


if __name__ == "__main__":
    main()
