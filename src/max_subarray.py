"""
Task 3: Maximum Subarray (Kadane's Algorithm)

This module implements Kadane's algorithm to find maximum-deviation intervals
in time-series sensor data. The goal is to identify sustained periods of
high deviation that may indicate early warning signs of low RUL.

Algorithm:
1. Compute absolute first differences: d[i] = |sensor[i] - sensor[i-1]|
2. Center around mean: x[i] = d[i] - mean(d)
3. Apply Kadane's algorithm to find maximum-sum subarray
4. Analyze RUL distribution in the max-deviation interval

Author: Jonathan A.
Date: 3/7/2026
"""

import numpy as np
from src.preprocessing import get_category_name


def compute_first_difference(signal):
    """
    Compute absolute first differences of a signal.

    Uses np.diff() which computes signal[i] - signal[i-1] for i=1 to n-1.
    Then takes absolute value.

    Args:
        signal: 1D numpy array

    Returns:
        Array of absolute first differences (length n-1)

    Note:
        The first element of the output corresponds to |signal[1] - signal[0]|
    """
    differences = np.abs(np.diff(signal)) # np.diff reduces length by 1 because it computes pairwise differences
    return differences


def center_signal(signal):
    """
    Center signal by subtracting mean.

    Args:
        signal: 1D numpy array

    Returns:
        Centered signal
    """
    mean_val = np.mean(signal)
    centered = signal - mean_val
    return centered


def kadane_algorithm(arr):
    """
    Kadane's Algorithm for Maximum Subarray Problem.

    Finds the contiguous subarray with the maximum sum.

    Algorithm Logic:
    - Track two values: max_sum (global maximum), current_sum (running sum)
    - For each element:
        1. Add element to current_sum
        2. If current_sum > max_sum: update max_sum and interval
        3. If current_sum < 0: reset to 0 and move start pointer

    Args:
        arr: 1D numpy array (can contain negative values)

    Returns:
        Tuple of (max_sum, start_index, end_index)
        - max_sum: Maximum subarray sum
        - start_index: Starting index of max subarray (inclusive)
        - end_index: Ending index of max subarray (inclusive)

    Example:
        arr = [-2, 1, -3, 4, -1, 2, 1, -5, 4]
        Returns: (6, 3, 6) corresponding to subarray [4, -1, 2, 1]
    """
    if len(arr) == 0:
        return 0, 0, 0

    max_sum = float('-inf')
    current_sum = 0

    start_index = 0
    temp_start = 0
    end_index = 0

    for i in range(len(arr)):
        current_sum += arr[i]

        # Update maximum if current sum is greater
        if current_sum > max_sum:
            max_sum = current_sum
            start_index = temp_start
            end_index = i

        # Reset if current sum becomes negative
        if current_sum < 0:
            current_sum = 0
            temp_start = i + 1

    # Handle case where all values are negative
    if max_sum < 0:
        max_idx = np.argmax(arr) # index of the least negative value
        return arr[max_idx], max_idx, max_idx
    
    return max_sum, start_index, end_index


def analyze_sensor_deviation(signal, rul_categories, rul_values):
    """
    Analyze a single sensor for maximum-deviation intervals.

    Pipeline:
    1. Compute absolute first differences
    2. Center by subtracting mean
    3. Apply Kadane's algorithm
    4. Analyze RUL distribution in max-deviation interval

    Args:
        signal: Sensor time series
        rul_categories: RUL category labels (0-3)
        rul_values: Original RUL values

    Returns:
        Dictionary with analysis results:
        - max_sum
        - start_idx
        - end_idx
        - category_distribution
        - avg_rul_in_interval
        - dominant_category
        - dominant_percentage
    """
    # Step 1: Compute first differences
    differences = compute_first_difference(signal)

    # Step 2: Center around mean
    centered = center_signal(differences)

    # Step 3: Apply Kadane's algorithm
    max_sum, start_idx, end_idx = kadane_algorithm(centered)

    # Adjust indices to map back to original signal
    # differences[0] corresponds to |signal[1] - signal[0]|
    # so interval [start_idx, end_idx] in differences maps to
    # [start_idx + 1, end_idx + 1] in the original signal
    signal_start = start_idx + 1
    signal_end = end_idx + 1

    # Step 4: Analyze RUL distribution in this interval
    interval_rul_categories = rul_categories[signal_start:signal_end + 1]
    interval_rul_values = rul_values[signal_start:signal_end + 1]

    # Count distribution across the 4 RUL categories
    category_distribution = {}
 
    
    for cat in range(4): # Categories 0 to 3
        count = np.sum(interval_rul_categories == cat) # count how many samples in this category
        # calculate percentage of total samples in the interval
        percentage = (count / len(interval_rul_categories)) * 100 if len(interval_rul_categories) > 0 else 0

        category_distribution[get_category_name(cat)] = {
            'count': int(count),
            'percentage': percentage
        }

    # Compute average RUL in this interval
    avg_rul = np.mean(interval_rul_values) if len(interval_rul_values) > 0 else 0

    # Find dominant RUL category in this interval
    unique, counts = np.unique(interval_rul_categories, return_counts=True)

    if len(unique) > 0:
        dominant_category = unique[np.argmax(counts)]
        dominant_percentage = (np.max(counts) / len(interval_rul_categories)) * 100
    else: #handle empty interval case
        dominant_category = -1
        dominant_percentage = 0

    return {
        'max_sum': max_sum,
        'start_idx': signal_start,
        'end_idx': signal_end,
        'category_distribution': category_distribution,
        'avg_rul_in_interval': avg_rul,
        'dominant_category': dominant_category,
        'dominant_percentage': dominant_percentage
    }


def analyze_all_sensors(sensor_data, sensor_names, rul_categories, rul_values):
    """
    Apply maximum deviation analysis to all available (50) sensors.

    Args:
        sensor_data: 2D array (n_samples, n_sensors)
        sensor_names: List of sensor column names
        rul_categories: RUL category labels
        rul_values: Original RUL values

    Returns:
        Dictionary mapping sensor_id to analysis results
    """
    results = {}

    # Analyze each sensor individually
    for sensor_idx, sensor_id in enumerate(sensor_names):
        signal = sensor_data[:, sensor_idx]

        analysis = analyze_sensor_deviation(signal, rul_categories, rul_values)
        results[sensor_id] = analysis # Store results per sensor

    return results


def rank_sensors_as_early_indicators(results):
    """
    Rank sensors as early indicators of low RUL.

    Strategy:
    Sensors that show their maximum-deviation interval when average RUL
    is still high are considered earlier indicators, because they show
    unusual behavior earlier in the machine lifecycle.

    Args:
        results: Output from analyze_all_sensors

    Returns:
        List of (sensor_id, avg_rul_in_interval, max_sum) tuples,
        sorted by avg_rul_in_interval descending
    """
    rankings = []

    for sensor_id, analysis in results.items(): #sensor_id is like 'sensor_00', analysis is the dict of results
        avg_rul = analysis['avg_rul_in_interval']
        max_sum = analysis['max_sum']
        rankings.append((sensor_id, avg_rul, max_sum))

    # Higher average RUL means the sensor's peak deviation happened earlier
    rankings.sort(key=lambda x: x[1], reverse=True)

    return rankings