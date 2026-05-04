import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the dataset from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Raw loaded data.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Data loaded successfully from {filepath}")
    print(f"[INFO] Shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset by handling missing values and removing duplicates.
    
    Steps:
    1. Check for missing values and fill numeric columns with median.
    2. Remove duplicate rows.
    
    Args:
        df (pd.DataFrame): Raw input data.
        
    Returns:
        pd.DataFrame: Cleaned data.
    """
    print("\n[INFO] Starting data cleaning...")
    
    # Report initial state
    print(f"[INFO] Missing values before cleaning:\n{df.isnull().sum()}")
    print(f"[INFO] Duplicates before cleaning: {df.duplicated().sum()}")
    
    # Handle missing values: fill numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print(f"[INFO] Filled missing values in '{col}' with median: {median_value:.2f}")
    
    # Remove duplicate rows
    before_dedup = len(df)
    df = df.drop_duplicates()
    after_dedup = len(df)
    print(f"[INFO] Removed {before_dedup - after_dedup} duplicate rows. New shape: {df.shape}")
    
    # Final state
    print(f"[INFO] Missing values after cleaning:\n{df.isnull().sum()}")
    print("[INFO] Data cleaning completed.")
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform feature engineering on the cleaned dataset.
    
    Steps:
    1. Encode categorical variables if any (using one-hot encoding).
    2. Create additional derived features if applicable.
    
    For this house price dataset, all features are numeric.
    However, we keep this function modular for future extension.
    
    Args:
        df (pd.DataFrame): Cleaned input data.
        
    Returns:
        pd.DataFrame: Data with engineered features.
    """
    print("\n[INFO] Starting feature engineering...")
    
    # Avoid SettingWithCopyWarning by making an explicit copy
    df = df.copy()
    
    # Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if categorical_cols:
        print(f"[INFO] Encoding categorical columns: {categorical_cols}")
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        print(f"[INFO] One-hot encoding applied. New shape: {df.shape}")
    else:
        print("[INFO] No categorical columns found. Skipping encoding.")
    
    # Example of derived feature: area per room
    if 'area' in df.columns and 'rooms' in df.columns:
        df['area_per_room'] = df['area'] / df['rooms'].replace(0, 1)
        print("[INFO] Created derived feature: 'area_per_room'")
    
    print("[INFO] Feature engineering completed.")
    return df


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """
    Scale features using StandardScaler (zero mean, unit variance).
    
    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Testing features.
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler) where scaler is the fitted StandardScaler.
    """
    print("\n[INFO] Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[INFO] Train feature mean (first 5): {X_train_scaled[:, :5].mean(axis=0)}")
    print(f"[INFO] Train feature std (first 5): {X_train_scaled[:, :5].std(axis=0)}")
    print("[INFO] Feature scaling completed.")
    
    return X_train_scaled, X_test_scaled, scaler


def split_data(df: pd.DataFrame, target_col: str = 'price', test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Split the dataset into training and testing sets.
    
    Args:
        df (pd.DataFrame): Full processed dataset.
        target_col (str): Name of the target column.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Seed for reproducibility.
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    print("\n[INFO] Splitting data into train/test sets...")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"[INFO] Training set size: {X_train.shape[0]} samples")
    print(f"[INFO] Testing set size: {X_test.shape[0]} samples")
    print(f"[INFO] Features: {feature_names}")
    print("[INFO] Data split completed.")
    
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    # Example standalone execution
    filepath = "data/house_prices.csv"
    df_raw = load_data(filepath)
    df_clean = clean_data(df_raw)
    df_engineered = engineer_features(df_clean)
    X_train, X_test, y_train, y_test, feature_names = split_data(df_engineered)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
