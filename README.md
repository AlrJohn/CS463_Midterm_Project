# Algorithmic Time-Series Segmentation and Condition Analysis

Algorithm-driven system to segment, cluster, and analyze time-series sensor data from a real water pump machine, **without using machine learning libraries**.

Three core algorithmic techniques are implemented from scratch:

1. **Divide-and-Conquer Segmentation** — Recursive variance-based time-series segmentation
2. **Variance-Based Clustering** — Top-down recursive clustering using median splits
3. **Kadane's Maximum Subarray** — Linear-time maximum deviation detection

---

## Project Structure

```
MidtermProject/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # Data loading, RUL categorization
│   ├── segmentation.py      # Task 1: Recursive D&C segmentation
│   ├── clustering.py        # Task 2: Variance-based clustering
│   ├── max_subarray.py      # Task 3: Kadane's algorithm
│   └── utils.py             # Shared helpers, visualization
├── data/
│   └── water_pump_data.csv  # Dataset (download separately — see below)
├── results/
│   └── figures/             # Generated plots (created on first run)
├── main.py                  # Main execution script
├── requirements.txt         # Dependencies
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download from Kaggle: [Water Pump RUL – Predictive Maintenance](https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance)

Place the CSV file at:
```
data/water_pump_data.csv
```

### 3. Run the analysis

```bash
python main.py --data_path data/water_pump_data.csv
```

**Optional arguments:**
- `--nrows 10000` — rows to load (default: 10000)
- `--seed 42` — random seed for reproducibility (default: 42)

---


## Requirements

- Python 3.7+
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- Matplotlib >= 3.4.0

---

## Dataset

**Source:** Water Pump RUL – Predictive Maintenance (Kaggle)
**Rows used:** First 10,000
**Sensors:** 50 available channels (sensor_00–sensor_51; sensor_15 and sensor_50 absent from dataset)
**RUL column:** Remaining Useful Life in hours, converted to 4 categories using Q10/Q50/Q90 quantiles

---

## Acknowledgments

- Dataset: [Kaggle – Water Pump RUL](https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance)
- Algorithms: Divide-and-conquer paradigm, Kadane's dynamic programming technique
