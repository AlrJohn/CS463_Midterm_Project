"""
Task 1: Divide-and-Conquer Time-Series Segmentation

This module implements recursive segmentation based on variance thresholds.
The algorithm recursively splits a time series into stable and unstable segments.

Algorithm:
1. Compute variance of current segment
2. If variance > threshold: recursively split into left and right halves
3. Else: mark segment as stable

Author: Jonathan A.
Date: 3/7/2026
"""

import numpy as np
from src.utils import compute_variance


class TimeSeriesSegmenter:
    """
    Divide-and-conquer segmentation for time series.

    This class implements a recursive segmentation algorithm that splits
    time series into stable regions based on variance thresholds.

    Attributes:
        threshold: Variance threshold for splitting
        min_segment_length: Minimum length to prevent infinite recursion
        segments: List of (start, end, variance) tuples
    """

    def __init__(self, threshold=None, min_segment_length=10):
        """
        Initialize segmenter.

        Args:
            threshold: Variance threshold (if None, will be computed adaptively)
            min_segment_length: Minimum segment size base case for recursion
        """
        self.threshold = threshold
        self.min_segment_length = min_segment_length
        self.segments = []


    def recursive_segment(self, signal, start, end):
        """
        Recursively segment a time series based on variance.

        Base Cases:
        1. Segment too small (< min_segment_length): return as-is
        2. Variance <= threshold: return as stable segment

        Recursive Case:
        - Split at midpoint and recurse on both halves

        Args:
            signal: Full signal array
            start: Start index of current segment
            end: End index of current segment (exclusive)

        Returns:
            List of (start, end, variance) tuples
        """
        # Base case 1: segment too small to keep splitting
        if end - start < self.min_segment_length:
            segment = signal[start:end]
            var = compute_variance(segment)
            return [(start, end, var)]

        # Compute variance of current segment
        segment = signal[start:end]
        var = compute_variance(segment)

        # Base case 2: low variance, so treat as stable
        if var <= self.threshold:
            return [(start, end, var)]

        # Recursive case: high variance, split into left and right halves
        mid = (start + end) // 2

        left_segments = self.recursive_segment(signal, start, mid)
        right_segments = self.recursive_segment(signal, mid, end)

        return left_segments + right_segments


    def segment(self, signal, adaptive_threshold=True):
        """
        Segment a time series signal.

        Args:
            signal: 1D numpy array to segment
            adaptive_threshold: If True, compute threshold from signal variance

        Returns:
            List of (start, end, variance) tuples representing segments
        """
        # Compute adaptive threshold if needed
        if adaptive_threshold or self.threshold is None:
            global_variance = compute_variance(signal)

            # Use 50% of the full-signal variance as the threshold
            # Segments with variance above this threshold will be split further
            self.threshold = global_variance * 0.5

        # Perform recursive segmentation
        self.segments = self.recursive_segment(signal, 0, len(signal))

        return self.segments

    def get_complexity_score(self):
        """
        Get segmentation complexity score.

        Complexity score = number of final segments.

        Returns:
            Number of segments
        """
        return len(self.segments)


def segment_multiple_sensors(df, sensor_ids, min_segment_length=10):
    """
    Apply divide-and-conquer segmentation to multiple sensors.

    Args:
        df: DataFrame containing sensor data
        sensor_ids: List of sensor column names
        min_segment_length: Minimum segment size

    Returns:
        Dictionary mapping sensor_id to results dict containing:
        - 'signal': Original signal
        - 'segments': List of (start, end, variance) tuples
        - 'complexity_score': Number of resulting segments
        - 'threshold': Threshold used for segmentation
    """
    results = {}

    for sensor_id in sensor_ids:
        # Extract signal for this sensor
        signal = df[sensor_id].values

        # Create segmenter and perform segmentation
        segmenter = TimeSeriesSegmenter(min_segment_length=min_segment_length)
        segments = segmenter.segment(signal, adaptive_threshold=True)

        # Complexity score = number of final segments
        complexity_score = segmenter.get_complexity_score()

        results[sensor_id] = {
            'signal': signal,
            'segments': segments,
            'complexity_score': complexity_score,
            'threshold': segmenter.threshold
        }

    return results


def summarize_segmentation_vs_rul(segmentation_results, rul_categories):
    """
    Summarize how segmentation results relate to RUL categories.

    For each sensor:
    - look at each segment
    - determine the majority RUL category inside that segment
    - count how many segments mostly belong to each RUL category

    Args:
        segmentation_results: Output from segment_multiple_sensors
        rul_categories: Array of true RUL category labels (0-3)

    Returns:
        Dictionary mapping sensor_id to a summary containing:
        - 'complexity_score'
        - 'segments_per_category'
        - 'segment_distribution'
    """
    summary = {}

    for sensor_id, result in segmentation_results.items():
        segments = result['segments']

        # Count how many segments are dominated by each RUL category
        segments_per_category = {0: 0, 1: 0, 2: 0, 3: 0}

        for start, end, _ in segments:
            # Get RUL categories inside this segment
            segment_rul = rul_categories[start:end]

            # Find majority RUL category for this segment
            unique, counts = np.unique(segment_rul, return_counts=True)
            majority_category = unique[np.argmax(counts)]

            # Count this segment under its majority RUL category
            segments_per_category[majority_category] += 1

        # Convert counts into percentages of total segments
        total_segments = len(segments)
        segment_distribution = {}

        for cat in range(4):
            if total_segments > 0:
                segment_distribution[cat] = (segments_per_category[cat] / total_segments) * 100
            else:
                segment_distribution[cat] = 0.0

        summary[sensor_id] = {
            'complexity_score': result['complexity_score'],
            'segments_per_category': segments_per_category,
            'segment_distribution': segment_distribution
        }

    return summary


def rank_sensors_by_complexity(segmentation_results):
    """
    Rank sensors by segmentation complexity score.

    Higher complexity score means more segments, which suggests
    more frequent changes in temporal behavior.

    Args:
        segmentation_results: Output from segment_multiple_sensors

    Returns:
        List of (sensor_id, complexity_score) sorted highest to lowest
    """
    ranked = []

    for sensor_id, result in segmentation_results.items():
        ranked.append((sensor_id, result['complexity_score']))

    ranked.sort(key=lambda x: x[1], reverse=True)

    return ranked
