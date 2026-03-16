"""
Utility functions for time-series analysis project.

This module provides helper functions for:
- Statistical computations
- Data standardization
- Visualization utilities

Author: Jonathan A.
Date: 3/7/2026
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def compute_variance(signal):
    """
    Compute variance of a signal segment.

    Args:
        signal: 1D numpy array

    Returns:
        Variance of the signal
    """
    if len(signal) == 0:
        return 0.0

    mean = np.mean(signal)
    variance = np.mean((signal - mean) ** 2)
    return variance


def standardize_data(data):
    """
    Standardize data using z-score normalization (mean=0, std=1).

    This is useful for clustering so all sensors contribute more equally
    even if their raw scales are different.

    Args:
        data: 2D numpy array (n_samples, n_features)

    Returns:
        Tuple of (standardized_data, means, stds)
    """
    means = np.mean(data, axis=0)
    stds = np.std(data, axis=0)

    # Avoid division by zero for constant features
    # If a feature has zero standard deviation, set it to 1
    # so the standardized values for that feature become 0
    stds[stds == 0] = 1.0

    # Standardize each feature by subtracting mean and dividing by std
    standardized = (data - means) / stds

    return standardized, means, stds


def plot_segmentation(signal, segments, title, save_path=None):
    """
    Visualize time-series segmentation results.

    Args:
        signal: Original time series
        segments: List of (start, end, variance) tuples
        title: Plot title
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(14, 6))

    # Plot the signal
    plt.plot(signal, 'b-', linewidth=0.8, alpha=0.7, label='Signal')

    # Color segments by variance level
    variances = [seg[2] for seg in segments]
    if len(variances) > 0:
        max_var = max(variances)

        for start, end, var in segments:
            # Color intensity based on variance
            color_intensity = var / max_var if max_var > 0 else 0
            color = plt.cm.RdYlGn_r(color_intensity)

            # Shade the segment region
            plt.axvspan(start, end, alpha=0.2, color=color)

            # Draw segment boundary
            plt.axvline(x=start, color='red', linestyle='--', linewidth=0.5, alpha=0.5)

    plt.xlabel('Time Index', fontsize=12)
    plt.ylabel('Sensor Value', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_all_segmentations(sensor_data, all_segments, save_path=None):
    """
    Create a combined figure with all 10 sensor segmentations.

    Args:
        sensor_data: Dictionary mapping sensor_id to signal array
        all_segments: Dictionary mapping sensor_id to segment list
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(5, 2, figsize=(18, 20))
    axes = axes.flatten()

    for idx, (sensor_id, signal) in enumerate(sensor_data.items()):
        ax = axes[idx]
        segments = all_segments[sensor_id]

        # Plot signal
        ax.plot(signal, 'b-', linewidth=0.6, alpha=0.7)

        # Color segments to indicate variance levels
        variances = [seg[2] for seg in segments]
        if len(variances) > 0:
            max_var = max(variances)

            for start, end, var in segments:
                color_intensity = var / max_var if max_var > 0 else 0
                color = plt.cm.RdYlGn_r(color_intensity)
                ax.axvspan(start, end, alpha=0.2, color=color)
                ax.axvline(x=start, color='red', linestyle='--', linewidth=0.3, alpha=0.5)

        ax.set_title(f'{sensor_id} ({len(segments)} segments)', fontsize=10, fontweight='bold')
        ax.set_xlabel('Time Index', fontsize=9)
        ax.set_ylabel('Value', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        'Divide-and-Conquer Segmentation Results (10 Sensors)',
        fontsize=16,
        fontweight='bold',
        y=0.995
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(cluster_to_class, class_names, save_path=None):
    """
    Plot cluster-to-class mapping as a heatmap.

    Args:
        cluster_to_class: 2D array (n_clusters, n_classes) with counts
        class_names: List of class names
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(10, 6))
    plt.imshow(cluster_to_class, cmap='YlOrRd', aspect='auto')
    plt.colorbar(label='Count')

    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.yticks(
        range(len(cluster_to_class)),
        [f'Cluster {i}' for i in range(len(cluster_to_class))]
    )

    # Add text annotations inside each cell
    for i in range(len(cluster_to_class)):
        for j in range(len(class_names)):
            plt.text(
                j,
                i,
                int(cluster_to_class[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=10
            )

    plt.xlabel('True RUL Category', fontsize=12)
    plt.ylabel('Assigned Cluster', fontsize=12)
    plt.title('Cluster-to-Class Mapping', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_task2_confusion_matrix(cluster_class_counts, save_path):
    """
    Save Task 2 confusion matrix image.

    Args:
        cluster_class_counts: 2D array (n_clusters, n_classes) with counts
        save_path: File path for the output image
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    class_names = [
        'Extremely Low',
        'Moderately Low',
        'Moderately High',
        'Extremely High'
    ]

    plot_confusion_matrix(cluster_class_counts, class_names, save_path=save_path)