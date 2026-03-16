"""
Main Execution Script for Algorithmic Time-Series Analysis Project

This script orchestrates all three tasks:
1. Divide-and-Conquer Segmentation
2. Variance-Based Clustering
3. Maximum Subarray (Kadane's Algorithm)

It also generates visualizations and verifies algorithm correctness via toy examples.

Usage:
    python main.py --data_path <path_to_csv>

Author: Algorithmic Time-Series Analysis Project
Date: 2026
"""

import numpy as np
import argparse
import os
import sys

# Import project modules
from src import preprocessing
from src import segmentation
from src import clustering
from src import max_subarray
from src import utils


def create_toy_examples():
    """
    Verify correctness of each algorithm on small, hand-crafted inputs
    with known expected outputs.

    Toy examples covered:
    1. Variance computation on [1, 2, 3, 4, 5] -> expected 2.0
    2. Segmentation on a signal with one stable and one unstable region
    3. Kadane's algorithm on [-2, 1, -3, 4, -1, 2, 1, -5, 4] -> expected sum=6, indices [3,6]
    4. Variance-based clustering on 4 well-separated clusters in 2D
    """
    print("\n" + "="*60)
    print("TOY EXAMPLE VERIFICATION")
    print("="*60)

    # ===== TOY EXAMPLE 1: Variance Computation =====
    print("\n--- 1. Variance Computation ---")
    test_signal = np.array([1, 2, 3, 4, 5])
    variance = utils.compute_variance(test_signal)
    expected_variance = 2.0
    status = "PASS" if abs(variance - expected_variance) < 0.01 else "FAIL"
    print(f"  Input:    [1, 2, 3, 4, 5]")
    print(f"  Expected: {expected_variance}")
    print(f"  Computed: {variance:.4f}")
    print(f"  Status:   {status}")

    # ===== TOY EXAMPLE 2: Segmentation =====
    print("\n--- 2. Divide-and-Conquer Segmentation ---")
    stable_region = np.ones(5) * 10          # [10, 10, 10, 10, 10] — very stable
    unstable_region = np.array([1, 10, 2, 9, 3])  # high variance
    test_signal = np.concatenate([stable_region, unstable_region])

    segmenter = segmentation.TimeSeriesSegmenter(min_segment_length=2)
    segments = segmenter.segment(test_signal, adaptive_threshold=True)

    print(f"  Input:     [10, 10, 10, 10, 10, 1, 10, 2, 9, 3]  (5 stable + 5 unstable)")
    print(f"  Threshold: {segmenter.threshold:.4f}")
    print(f" Expected 6 segments: 1 stable (0-5), 5 unstable (5-6, 6-7, 7-8, 8-9, 9-10)")
    print(f"  Segments found: {len(segments)}")
    for start, end, var in segments:
        print(f"    [{start}:{end}]  variance={var:.4f}")

    # ===== TOY EXAMPLE 3: Clustering =====
    print("\n--- 3. Variance-Based Clustering ---")
    # Create 4 well-separated clusters in 2D
    cluster1 = np.random.randn(10, 2) + np.array([0, 0]) # 10 points around (0,0) Ex : [[0.1, -0.2], [-0.5, 0.3], ...]
    cluster2 = np.random.randn(10, 2) + np.array([5, 5]) # 10 points around (5,5) Ex : [[5.2, 4.8], [6.1, 5.3], ...]
    cluster3 = np.random.randn(10, 2) + np.array([0, 5]) # 10 points around (0,5)
    cluster4 = np.random.randn(10, 2) + np.array([5, 0]) # 10 points around (5,0)
    test_data = np.vstack([cluster1, cluster2, cluster3, cluster4]) # 40 points. cols = 2 and rows = 40

    test_data_std, _, _ = utils.standardize_data(test_data) # Standardize before clustering
    clusterer = clustering.VarianceBasedClusterer(n_clusters=4) 
    clusterer.fit(test_data_std) # Fit clustering model

    print(f"  Input:  4 synthetic clusters (10 points each) in 2D, well-separated")
    print(f"  Cluster sizes:")
    for i in range(4):
        size = np.sum(clusterer.labels_ == i)
        print(f"    Cluster {i}: {size} points")


    # ===== TOY EXAMPLE 4: Kadane's Algorithm =====
    print("\n--- 4. Kadane's Maximum Subarray ---")
    test_array = np.array([-2, 1, -3, 4, -1, 2, 1, -5, 4])
    max_sum, start, end = max_subarray.kadane_algorithm(test_array)
    expected_max = 6
    expected_start = 3
    expected_end = 6
    status = "PASS" if (max_sum == expected_max and start == expected_start and end == expected_end) else "FAIL"
    print(f"  Input:          [-2, 1, -3, 4, -1, 2, 1, -5, 4]")
    print(f"  Expected:       max_sum=6, indices=[3,6], subarray=[4, -1, 2, 1]")
    print(f"  Computed:       max_sum={max_sum}, indices=[{start},{end}], "
          f"subarray={test_array[start:end+1]}")
    print(f"  Status:         {status}")

    print("\n" + "="*60)
    print("TOY EXAMPLES COMPLETE")
    print("="*60)

def run_task1(preprocessed_data: dict):
    """
    Execute Task 1: Divide-and-Conquer Segmentation.

    Steps performed:
      1. Segment each of the 10 selected sensors recursively by variance
      2. Visualize all 10 segmentations in a combined figure
      3. Compute and print Segmentation Complexity Score per sensor
      4. Analyze segmentation distribution vs. RUL categories
      5. Report temporal dynamics ranked by complexity score

    Args:
        preprocessed_data: Output from preprocessing.preprocess_pipeline()
    """
    print("\n" + "#"*60)
    print("= TASK 1: DIVIDE-AND-CONQUER SEGMENTATION")
    print("="*60)

    df = preprocessed_data['df']
    selected_sensors = preprocessed_data['selected_sensors']
    rul_categories = preprocessed_data['rul_categories']

    # Steps 1–2: Segment each selected sensor
    seg_results = segmentation.segment_multiple_sensors(df, selected_sensors, min_segment_length=10)

    # Step 3: Visualize all 10 segmentations
    print("\nGenerating visualizations...")
    sensor_data_dict = {sid: df[sid].values for sid in selected_sensors}
    all_segments_dict = {sid: seg_results[sid]['segments'] for sid in selected_sensors}

    utils.plot_all_segmentations(
        sensor_data_dict,
        all_segments_dict,
        save_path='results/figures/task1_segmentations.png'
    )
    print("Saved: results/figures/task1_segmentations.png")

    # Step 4: Print Segmentation Complexity Score per sensor
    print("\n" + "="*60)
    print("SEGMENTATION COMPLEXITY SCORES")
    print("="*60)

    for sensor_id in selected_sensors:
        complexity = seg_results[sensor_id]['complexity_score']
        threshold = seg_results[sensor_id]['threshold']
        print(f"{sensor_id}: {complexity} segments (threshold = {threshold:.4f})")

    # Step 5: Summarize segmentation results vs RUL categories
    print("\n" + "="*60)
    print("SEGMENTATION VS RUL CATEGORY SUMMARY")
    print("="*60)

    rul_summary = segmentation.summarize_segmentation_vs_rul(seg_results, rul_categories)

    category_names = [
        'Extremely Low RUL',
        'Moderately Low RUL',
        'Moderately High RUL',
        'Extremely High RUL'
    ]

    for sensor_id in selected_sensors:
        print(f"\n{sensor_id}:")
        print(f"  Complexity Score: {rul_summary[sensor_id]['complexity_score']}")

        print("  Segments per majority RUL category:")
        for cat in range(4):
            count = rul_summary[sensor_id]['segments_per_category'][cat]
            pct = rul_summary[sensor_id]['segment_distribution'][cat]
            print(f"    {category_names[cat]}: {count} segments ({pct:.1f}%)")

    # Step 6: Report temporal dynamics ranked by complexity score
    print("\n" + "="*60)
    print("TEMPORAL DYNAMICS: SENSORS RANKED BY COMPLEXITY")
    print("="*60)

    ranked_sensors = segmentation.rank_sensors_by_complexity(seg_results)

    for rank, (sensor_id, complexity) in enumerate(ranked_sensors, start=1):
        print(f"{rank:2d}. {sensor_id}: {complexity} segments")

    print("\nInterpretation:")
    print("- Higher complexity score means the sensor signal was split into more segments.")
    print("- More segments suggest more frequent changes in behavior over time.")
    print("- Fewer segments suggest a more stable signal over time.")



def run_task2(preprocessed_data: dict):
    """
    Execute Task 2: Variance-Based Divide-and-Conquer Clustering.

    Steps performed:
      1. Apply clustering to all 10,000 instances × all sensor dimensions → 4 clusters
      2. Print majority class count per cluster (and purity)
      3. Print cluster-to-RUL mapping discussion

    Args:
        preprocessed_data: Output from preprocessing.preprocess_pipeline()
    """
    print("\n" + "="*60)
    print("TASK 2: VARIANCE-BASED CLUSTERING")
    print("="*60)

    sensor_data = preprocessed_data['sensor_data']
    rul_categories = preprocessed_data['rul_categories']

    # Step 1: Standardize then cluster
    print("\nStandardizing sensor data...")
    sensor_data_std, _, _ = utils.standardize_data(sensor_data)
    print(f"Standardized {sensor_data_std.shape[0]} samples x {sensor_data_std.shape[1]} features")

    print("\nApplying variance-based divide-and-conquer clustering...")
   
    clusterer = clustering.VarianceBasedClusterer(n_clusters=4)
    clusterer.fit(sensor_data_std)

    labels = clusterer.labels_

    cluster_class_counts, majority_classes, majority_counts = clustering.evaluate_clusters(
        labels, rul_categories, n_clusters=4, n_classes=4
    )

    print("Cluster-to-class counts:")
    print(cluster_class_counts)
    print()

    for i in range(4):
        print(f"Cluster {i}: majority class = {majority_classes[i]}, majority count = {majority_counts[i]}")

    # Save the confusion matrix image for Task 2
    conf_matrix_path = 'results/figures/task2_confusion_matrix.png'
    utils.save_task2_confusion_matrix(cluster_class_counts, conf_matrix_path)
    print(f"Saved: {conf_matrix_path}")

def run_task3(preprocessed_data: dict):
    """
    Execute Task 3: Maximum Deviation Analysis (Kadane's Algorithm).

    Steps performed:
      1. For each sensor: compute d[i] = |s[i]-s[i-1]|, then x[i] = d[i] - mean(d)
      2. Apply Kadane's algorithm to get start index, end index, and total deviation
      3. Check dominant RUL category in the max-deviation interval
      4. Repeat for all available sensors
      5. Rank sensors as early indicators of low RUL

    Args:
        preprocessed_data: Output from preprocessing.preprocess_pipeline()
    """
    print("\n" + "#" * 60)
    print("# TASK 3: MAXIMUM DEVIATION ANALYSIS")
    print("#" * 60)

    sensor_data = preprocessed_data['sensor_data']
    sensor_names = preprocessed_data['sensor_names']
    rul_categories = preprocessed_data['rul_categories']
    rul_values = preprocessed_data['rul_values']

    # Steps 1-4: Analyze all sensors
    results = max_subarray.analyze_all_sensors(sensor_data, sensor_names, rul_categories, rul_values)

    # Steps 2-4: Print per-sensor Kadane results
    print("\n" + "=" * 100)
    print("TASK 3 RESULTS FOR ALL SENSORS")
    print("=" * 100)
    print("\nFor each sensor, this shows:")
    print("- Start and end index of the maximum-deviation interval")
    print("- Maximum subarray sum (total deviation)")
    print("- Dominant RUL category in that interval")
    print("- Percentage of that dominant category")
    print("- Average RUL in that interval\n")

    header = (
        f"{'Sensor':<12} {'Start':>6} {'End':>6} {'Max Sum':>12} "
        f"{'Dominant Class':>15} {'Dom %':>8} {'Avg RUL':>10}"
    )
    print(header)
    print("-" * 100)

    for sensor_id in sensor_names:
        analysis = results[sensor_id]

        print(
            f"{sensor_id:<12} "
            f"{analysis['start_idx']:>6} "
            f"{analysis['end_idx']:>6} "
            f"{analysis['max_sum']:>12.4f} "
            f"{analysis['dominant_category']:>15} "
            f"{analysis['dominant_percentage']:>7.1f}% "
            f"{analysis['avg_rul_in_interval']:>10.2f}"
        )

    print("-" * 100)
    print(f"Total sensors analyzed: {len(results)}")

    # Step 3: Brief interpretation of dominant RUL category
    print("\n" + "=" * 60)
    print("INTERPRETATION OF RUL CATEGORY ALIGNMENT")
    print("=" * 60)

    for sensor_id in sensor_names:
        analysis = results[sensor_id]
        dom_cat = analysis['dominant_category']
        dom_pct = analysis['dominant_percentage']

        print(f"\n{sensor_id}:")
        print(f"- Max-deviation interval: [{analysis['start_idx']}, {analysis['end_idx']}]")
        print(f"- Dominant RUL category: {dom_cat} ({dom_pct:.1f}%)")

        if dom_pct >= 70:
            print("- Interpretation: This interval aligns strongly with one RUL category.")
        elif dom_pct >= 50:
            print("- Interpretation: This interval mostly falls in one RUL category, but with some mixing.")
        else:
            print("- Interpretation: This interval is mixed across multiple RUL categories.")

    # Step 5: Rank sensors as early indicators
    rankings = max_subarray.rank_sensors_as_early_indicators(results)

    print("\n" + "=" * 80)
    print("EARLY INDICATOR RANKING")
    print("=" * 80)
    print("\nSensors are ranked by average RUL in their max-deviation interval.")
    print("Higher average RUL means the sensor shows strong deviation earlier in the machine lifecycle.\n")

    print(f"{'Rank':<6} {'Sensor':<12} {'Avg RUL in Interval':<22} {'Max Sum':<12}")
    print("-" * 80)

    for rank, (sensor_id, avg_rul, max_sum) in enumerate(rankings, 1):
        print(f"{rank:<6} {sensor_id:<12} {avg_rul:<22.2f} {max_sum:<12.4f}")

    #Strongest early indicators
    print("\n" + "=" * 60)
    print("EARLY INDICATOR DISCUSSION")
    print("=" * 60)

    top_5 = rankings[:5]

    print("\nTop sensors that may act as early indicators of low RUL:")
    for rank, (sensor_id, avg_rul, max_sum) in enumerate(top_5, 1):
        print(
            f"{rank}. {sensor_id} -> avg RUL in max-deviation interval = {avg_rul:.2f}, "
            f"max deviation sum = {max_sum:.4f}"
        )

    print("\nInterpretation:")
    print("- Sensors near the top of the ranking show their strongest sustained deviation while RUL is still relatively high.")
    print("- That suggests they may provide earlier warning signs before the machine reaches critical low-RUL stages.")
    print("- Sensors lower in the ranking tend to show their strongest deviation later, when the machine is already closer to failure.")



def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Algorithmic Time-Series Analysis')
    parser.add_argument('--data_path', type=str, default='data/water_pump_data.csv',
                        help='Path to the water pump dataset CSV file')
    parser.add_argument('--nrows', type=int, default=10000,
                        help='Number of rows to load from dataset')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    os.makedirs('results/figures', exist_ok=True)

    print("\n" + "="*60)
    print("ALGORITHMIC TIME-SERIES ANALYSIS PROJECT")
    print("="*60)
    print(f"Dataset: {args.data_path}")
    print(f"Number of rows: {args.nrows}")
    print(f"Random seed: {args.seed}")

    np.random.seed(args.seed)

    try:
        # ===== PREPROCESSING =====
        preprocessed_data = preprocessing.preprocess_pipeline(args.data_path, nrows=args.nrows, random_seed=args.seed)

        # ===== TOY EXAMPLES =====
        create_toy_examples()

        # ===== TASK 1 =====
        run_task1(preprocessed_data)

        # ===== TASK 2 =====
        run_task2(preprocessed_data)

        # ===== TASK 3 =====
        run_task3(preprocessed_data)

        print("\n" + "="*60)
        print("PROJECT EXECUTION COMPLETE")
        print("="*60)
        print("\nGenerated figures:")
        print("  results/figures/task1_segmentations.png")
        print("  results/figures/task2_confusion_matrix.png")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease ensure the dataset is available at the specified path.")
        print("Download from: https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
