import numpy as np

""" 
Task 2: Divide-and-Conquer Clustering 
This module implements a recursive top-down clustering algorithm using variance-based splitting (similar to decision tree splitting). 

Algorithm:  1. Start with all data as one cluster 
            2. Find dimension with highest variance 
            3. Split at median of that dimension 
            4. Recursively split each half until desired number of clusters 

Author: Jonathan A.
Date: 3/7/2026 
"""

class VarianceBasedClusterer:
    """
    Recursive top-down clustering using variance-based splitting.

    This algorithm recursively divides the data by finding the sensor
    dimension with highest variance and splitting at its median value.

    Attributes:
        n_clusters: Target number of clusters
        labels_: Cluster assignment for each time sample
    """

    def __init__(self, n_clusters=4):
        """
        Initialize clusterer.

        Args:
            n_clusters: Number of clusters to create
        """
        self.n_clusters = n_clusters
        self.labels_ = None

    def find_max_variance_dimension(self, data):
        """
        Find the dimension with highest variance.

        Args:
            data: 2D array (n_samples, n_features/sensors)

        Returns:
            Index of sensor dimension with highest variance
        """
        variances = np.var(data, axis=0)  # compute variance for each sensor/column
        return np.argmax(variances)  # return index of sensor with largest variance


    def split_at_median(self, data, indices, dimension):
        """
        Split data at median value of specified sensor dimension.

        Args:
            data: 2D array (n_samples, n_features/sensors)
            indices: Array of indices for current subset
            dimension: Feature sensor dimension to split on

        Returns:
            Tuple of (left_indices, right_indices)
        """
        # Get values of the chosen sensor dimension for only the current subset of samples
        values = data[indices, dimension]

        # Compute median of those values
        median = np.median(values)

        # Split into left (< median) and right (>= median)
        left_indices = indices[values < median]
        right_indices = indices[values >= median]

        # Handling edge case: split fails, such as when all values are the same
        if len(left_indices) == 0 or len(right_indices) == 0:
            # Force a split by taking the first half and second half of indices
            mid = len(indices) // 2
            left_indices = indices[:mid]
            right_indices = indices[mid:]

        return left_indices, right_indices

    def recursive_split(self, data, indices, cluster_id, k):
        """
        Recursively split data into k clusters.

        Base Case:
            If k == 1, return current indices as one cluster

        Recursive Case:
            1. Find dimension with max variance
            2. Split at median of that dimension
            3. Recursively split left half into k//2 clusters
            4. Recursively split right half into k - k//2 clusters

        Args:
            data: Full dataset (n_samples, n_features/sensors)
            indices: Indices of time samples in current subset
            cluster_id: Starting cluster ID for this split
            k: Number of clusters to create from this subset

        Returns:
            List of (indices, cluster_id) tuples
        """
        # Base case: only one cluster needed, so stop splitting
        if k == 1 or len(indices) <= 1:
            return [(indices, cluster_id)]

        # Find sensor dimension with highest variance in the current subset
        split_dim = self.find_max_variance_dimension(data[indices])

        # Split current subset at the median of that sensor
        left_indices, right_indices = self.split_at_median(data, indices, split_dim)

        # Decide how many clusters go to left and right side
        k_left = k // 2
        k_right = k - k_left

        # Recursively split left side
        left_clusters = self.recursive_split(
            data, left_indices, cluster_id, k_left
        )  # left side keeps same starting cluster ID

        # Recursively split right side
        right_clusters = self.recursive_split(
            data, right_indices, cluster_id + k_left, k_right
        )  # right side starts after left side's cluster IDs

        return left_clusters + right_clusters  # combine all resulting clusters

    def fit(self, data):
        """
        Fit the clustering model to data.

        Args:
            data: 2D array (n_samples, n_features/sensors)

        Returns:
            Self with fitted labels_
        """
        n_samples = data.shape[0]

        # Initialize all time samples with default label 0
        self.labels_ = np.zeros(n_samples, dtype=int)

        # Start recursive splitting using all sample indices
        all_indices = np.arange(n_samples)
        clusters = self.recursive_split(data, all_indices, 0, self.n_clusters)

        # Assign final cluster labels
        for indices, cluster_id in clusters:
            self.labels_[indices] = cluster_id  # assign this cluster ID to all samples in that subset

        return self


def evaluate_clusters(labels, true_categories, n_clusters=4, n_classes=4):
    """
    Evaluate clustering results against true RUL categories.

    Computes:
        1. Count of each true class inside each cluster
        2. Majority class for each cluster
        3. Majority class count for each cluster

    Args:
        labels: Assigned cluster labels
        true_categories: True RUL category labels (0-3)
        n_clusters: Number of clusters
        n_classes: Number of true classes

    Returns:
        cluster_class_counts: Matrix of shape (n_clusters, n_classes)
        majority_classes: Majority class for each cluster
        majority_counts: Count of the majority class in each cluster
    """
    # Matrix where row = cluster and column = true class
    cluster_class_counts = np.zeros((n_clusters, n_classes), dtype=int)

    majority_classes = []
    majority_counts = []

    for cluster_id in range(n_clusters):
        # Get all samples belonging to this cluster
        cluster_mask = labels == cluster_id
        cluster_truth = true_categories[cluster_mask]

        # Count how many samples of each true class are inside this cluster
        for class_id in range(n_classes):
            cluster_class_counts[cluster_id, class_id] = np.sum(cluster_truth == class_id)

        # Find which true class appears most in this cluster
        majority_class = np.argmax(cluster_class_counts[cluster_id])
        majority_count = cluster_class_counts[cluster_id, majority_class]

        majority_classes.append(majority_class)
        majority_counts.append(majority_count)

    return cluster_class_counts, majority_classes, majority_counts

