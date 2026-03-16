"""
Data preprocessing module for water pump RUL dataset.

This module handles:
- Loading the dataset
- Converting RUL to 4 categorical classes using quantiles
- Data validation and cleaning
- Extracting sensor columns

Author: Jonathan A.
Date: 3/7/2026
"""

import numpy as np
import pandas as pd


def load_dataset(filepath, nrows=10000):
    """
    Load the water pump RUL dataset.

    Args:
        filepath: Path to the CSV file
        nrows: Number of rows to load

    Returns:
        Pandas DataFrame with loaded data

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    try:
        df = pd.read_csv(filepath, nrows=nrows)
        print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {filepath}")


def create_rul_categories(rul_values):
    """
    Convert continuous RUL values to 4 categorical classes using quantiles.

    Categories:
    - Extremely Low RUL (0): rul < Q10
    - Moderately Low RUL (1): Q10 <= rul < Q50
    - Moderately High RUL (2): Q50 <= rul < Q90
    - Extremely High RUL (3): rul >= Q90

    Args:
        rul_values: Array of continuous RUL values

    Returns:
        Tuple of (category_labels, quantile_boundaries)
        category_labels: Array of integers (0, 1, 2, 3)
        quantile_boundaries: Dictionary with Q10, Q50, Q90 values
    """
    # Compute quantiles
    q10 = np.percentile(rul_values, 10)
    q50 = np.percentile(rul_values, 50)  # median
    q90 = np.percentile(rul_values, 90)

    quantiles = {
        'Q10': q10,
        'Q50': q50,
        'Q90': q90
    }

    # Create categorical labels
    categories = np.zeros(len(rul_values), dtype=int)

    categories[rul_values < q10] = 0
    categories[(rul_values >= q10) & (rul_values < q50)] = 1
    categories[(rul_values >= q50) & (rul_values < q90)] = 2
    categories[rul_values >= q90] = 3

    # Print distribution
    category_names = [
        'Extremely Low RUL',
        'Moderately Low RUL',
        'Moderately High RUL',
        'Extremely High RUL'
    ]

    print("\n=== RUL Category Distribution ===")
    print(f"Q10 (10th percentile): {q10:.2f} hours")
    print(f"Q50 (50th percentile): {q50:.2f} hours")
    print(f"Q90 (90th percentile): {q90:.2f} hours")
    print("\nCategory Counts:")

    for i, name in enumerate(category_names):
        count = np.sum(categories == i)
        percentage = (count / len(categories)) * 100
        print(f"  {name} (Class {i}): {count} ({percentage:.1f}%)")

    return categories, quantiles


def get_category_name(category_id):
    """
    Convert category ID to the correct category name.

    Args:
        category_id: Integer 0-3

    Returns:
        Category name string
    """
    names = {
        0: 'Extremely Low RUL',
        1: 'Moderately Low RUL',
        2: 'Moderately High RUL',
        3: 'Extremely High RUL'
    }
    return names.get(category_id, 'Unknown')


def get_available_sensors(df):
    """
    Detect which sensor columns are actually present in the dataset.

    Args:
        df: DataFrame containing sensor columns

    Returns:
        List of available sensor column names
    """
    # Check which sensors from sensor_00 to sensor_51 exist
    available_sensors = []

    for i in range(52):
        col_name = f'sensor_{i:02d}'
        if col_name in df.columns:
            available_sensors.append(col_name)

    return available_sensors


def extract_sensor_columns(df):
    """
    Extract all available sensor columns as a numpy array.

    Args:
        df: DataFrame containing sensor columns

    Returns:
        Tuple of (sensor_data, sensor_names)
        sensor_data: 2D numpy array (n_samples, n_sensors)
        sensor_names: List of sensor column names
    """
    # Detect available sensors
    sensor_cols = get_available_sensors(df)

    if len(sensor_cols) == 0:
        raise ValueError("No sensor columns found in dataset!")

    # Report missing sensors if any
    all_expected = [f'sensor_{i:02d}' for i in range(52)]
    missing_cols = [col for col in all_expected if col not in sensor_cols]

    if missing_cols:
        print(f"\nWarning: {len(missing_cols)} sensors missing from dataset:")
        print(f"Missing: {missing_cols}")

    # Extract only available sensor columns as numpy array
    sensor_data = df[sensor_cols].to_numpy()
    print(f"Extracted sensor data: {sensor_data.shape} ({len(sensor_cols)} sensors available)")

    return sensor_data, sensor_cols


def remove_rows_with_missing(df):
    """
    Remove rows with any missing values.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (cleaned_df, num_removed)
        cleaned_df: DataFrame with missing rows removed
        num_removed: Number of rows removed
    """
    original_len = len(df)
    cleaned_df = df.dropna()
    num_removed = original_len - len(cleaned_df)

    if num_removed > 0:
        print(f"Removed {num_removed} rows with missing data. Cleaned dataset now has {len(cleaned_df)} rows.")

    return cleaned_df, num_removed


def select_random_sensors(available_sensors, n_sensors=10, random_seed=42):
    """
    Randomly select sensor IDs for analysis from available sensors.

    Args:
        available_sensors: List of available sensor IDs
        n_sensors: Number of sensors to select
        random_seed: Random seed for reproducibility

    Returns:
        List of selected sensor IDs
    """
    np.random.seed(random_seed)

    # Ensure we don't try to select more than available
    n_to_select = min(n_sensors, len(available_sensors))

    if n_to_select < n_sensors:
        print(f"\nOnly {len(available_sensors)} sensors available, selecting all of them")

    # Random selection
    selected_indices = np.random.choice(len(available_sensors), n_to_select, replace=False)
    selected_sensors = [available_sensors[i] for i in sorted(selected_indices)]

    print(f"\n=== Selected {n_to_select} Random Sensors ===")
    print(f"Sensor IDs: {selected_sensors}")

    return selected_sensors


def preprocess_pipeline(filepath, nrows=10000, random_seed=42):
    """
    Complete preprocessing pipeline.

    This function:
    1. Loads the dataset
    2. Checks and removes missing data
    3. Creates RUL categories
    4. Extracts sensor data
    5. Selects random sensors for Task 1

    Args:
        filepath: Path to CSV file
        nrows: Number of rows to load
        random_seed: Random seed for reproducibility

    Returns:
        Dictionary containing:
        - 'df': Cleaned DataFrame
        - 'sensor_data': 2D array of all sensor values
        - 'sensor_names': List of available sensor column names
        - 'rul_categories': Array of RUL category labels (0-3)
        - 'rul_values': Original RUL values
        - 'quantiles': RUL quantile boundaries
        - 'selected_sensors': List of sensor IDs for Task 1
        - 'num_removed': Number of rows removed due to missing data
    """
    print("PREPROCESSING PIPELINE")

    # Step 1: Load data
    df = load_dataset(filepath, nrows)

    # Step 2: Remove rows with missing data
    df, num_removed = remove_rows_with_missing(df)

    # Step 3: Create RUL categories
    rul_values = df['rul'].values
    rul_categories, quantiles = create_rul_categories(rul_values)

    # Step 4: Extract sensor data
    sensor_data, sensor_names = extract_sensor_columns(df)

    # Step 5: Select random sensors for Task 1
    selected_sensors = select_random_sensors(
        available_sensors=sensor_names,
        n_sensors=10,
        random_seed=random_seed
    )

    print("PREPROCESSING COMPLETE")

    return {
        'df': df,
        'sensor_data': sensor_data,
        'sensor_names': sensor_names,
        'rul_categories': rul_categories,
        'rul_values': rul_values,
        'quantiles': quantiles,
        'selected_sensors': selected_sensors,
        'num_removed': num_removed
    }