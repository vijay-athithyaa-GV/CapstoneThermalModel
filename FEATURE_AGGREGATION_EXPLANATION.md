# How 480 Parameters Become 6 Features

This document explains the aggregation step that converts 480 Hjorth parameters into a 6-dimensional feature vector.

---

## 📊 The Transformation

```
480 Parameters (160 signals × 3 parameters)
    ↓
Statistical Aggregation
    ↓
6 Features (mean and std of each parameter type)
```

---

## 🔢 Step-by-Step Breakdown

### Step 1: Compute Hjorth Parameters for Each Signal

**Input**: 160 column signals (each signal has 120 temperature values)

**Process**: For each of the 160 signals, compute 3 Hjorth parameters:

```python
# busbar/preprocessing.py, lines 104-118
def hjorth_parameters_per_signal(signals: np.ndarray):
    n_signals = signals.shape[0]  # 160 signals
    
    activity = np.zeros(n_signals, dtype=np.float32)      # 160 values
    mobility = np.zeros(n_signals, dtype=np.float32)      # 160 values
    complexity = np.zeros(n_signals, dtype=np.float32)    # 160 values
    
    for i in range(n_signals):
        a, m, c = hjorth_parameters(signals[i])  # Compute for each signal
        activity[i] = a
        mobility[i] = m
        complexity[i] = c
    
    return activity, mobility, complexity
```

**Output**: 
- `activity`: array of 160 values (one per signal)
- `mobility`: array of 160 values (one per signal)
- `complexity`: array of 160 values (one per signal)

**Total**: 160 + 160 + 160 = **480 parameters**

---

### Step 2: Aggregate to 6 Features

**Input**: 3 arrays of 160 values each (480 total parameters)

**Process**: Compute mean and standard deviation of each parameter type

```python
# busbar/features.py, lines 12-27
def aggregate_hjorth_features(
    activity: np.ndarray,      # 160 values
    mobility: np.ndarray,       # 160 values
    complexity: np.ndarray,    # 160 values
) -> np.ndarray:
    def safe_stats(x: np.ndarray):
        if x.size == 0:
            return 0.0, 0.0
        return float(np.nanmean(x)), float(np.nanstd(x))  # Mean and std
    
    # Compute mean and std for Activity
    a_mean, a_std = safe_stats(activity)      # 2 values
    
    # Compute mean and std for Mobility
    m_mean, m_std = safe_stats(mobility)      # 2 values
    
    # Compute mean and std for Complexity
    c_mean, c_std = safe_stats(complexity)     # 2 values
    
    # Combine into 6-D feature vector
    features = np.array([a_mean, a_std, m_mean, m_std, c_mean, c_std], dtype=np.float32)
    return features
```

**Output**: 6-dimensional feature vector:
```
[mean(activity), std(activity),
 mean(mobility), std(mobility),
 mean(complexity), std(complexity)]
```

---

## 📐 Mathematical Details

### What Mean Represents

**Mean** captures the **average behavior** across all signals:

- `mean(activity)`: Average temperature variation across all columns
  - High value = overall high temperature variation
  - Low value = overall uniform temperature

- `mean(mobility)`: Average rate of temperature change across all columns
  - High value = overall rapid temperature changes
  - Low value = overall gradual temperature changes

- `mean(complexity)`: Average pattern complexity across all columns
  - High value = overall complex temperature patterns
  - Low value = overall simple temperature patterns

### What Standard Deviation Represents

**Standard Deviation** captures the **variability** across signals:

- `std(activity)`: How much temperature variation differs between columns
  - High value = some columns have very different variation than others
  - Low value = all columns have similar variation

- `std(mobility)`: How much rate of change differs between columns
  - High value = some columns change much faster than others
  - Low value = all columns change at similar rates

- `std(complexity)`: How much pattern complexity differs between columns
  - High value = some columns have very different patterns than others
  - Low value = all columns have similar patterns

---

## 🎯 Why This Aggregation?

### Problem: Too Many Features

- **480 parameters** is too many for machine learning
- RandomForest would struggle with 480 features
- Risk of overfitting with limited training data

### Solution: Statistical Summarization

- **Mean**: Captures overall/central tendency
- **Standard Deviation**: Captures variability/spread
- **6 features**: Perfect size for RandomForest
- **Interpretable**: Each feature has clear meaning

### Why Mean + Std?

These two statistics together capture:
1. **Central tendency** (mean) - what's typical
2. **Variability** (std) - how much things vary

Together they provide a complete statistical summary of the 480 parameters.

---

## 📊 Visual Example

### Input: 480 Parameters

```
Activity values (160):
[0.0, 0.0, 0.0, ..., 400.0, 400.0, 0.0, 0.0, ...]
 ↑ left columns (uniform)    ↑ middle (hot spot)    ↑ right (uniform)

Mobility values (160):
[0.0, 0.0, 0.0, ..., 0.8, 0.8, 0.0, 0.0, ...]
 ↑ left columns (no change)  ↑ middle (rapid)      ↑ right (no change)

Complexity values (160):
[0.0, 0.0, 0.0, ..., 1.2, 1.2, 0.0, 0.0, ...]
 ↑ left columns (simple)    ↑ middle (complex)    ↑ right (simple)
```

### Aggregation Process

```python
# Activity aggregation
mean(activity) = (0.0 + 0.0 + ... + 400.0 + 400.0 + ... + 0.0) / 160 = 25.0
std(activity) = sqrt(variance of all 160 activity values) = 15.0

# Mobility aggregation
mean(mobility) = (0.0 + 0.0 + ... + 0.8 + 0.8 + ... + 0.0) / 160 = 0.05
std(mobility) = sqrt(variance of all 160 mobility values) = 0.10

# Complexity aggregation
mean(complexity) = (0.0 + 0.0 + ... + 1.2 + 1.2 + ... + 0.0) / 160 = 0.08
std(complexity) = sqrt(variance of all 160 complexity values) = 0.15
```

### Output: 6 Features

```python
features = [
    25.0,   # mean(activity) - average temperature variation
    15.0,   # std(activity) - variability in temperature variation
    0.05,   # mean(mobility) - average rate of change
    0.10,   # std(mobility) - variability in rate of change
    0.08,   # mean(complexity) - average pattern complexity
    0.15    # std(complexity) - variability in pattern complexity
]
```

---

## 🔍 Real-World Interpretation

### Example: Busbar with Hot Spot in Middle

**480 Parameters**:
- Left columns (0-50): Low activity, low mobility, low complexity
- Middle columns (51-110): **High activity, high mobility, high complexity** (hot spot!)
- Right columns (111-159): Low activity, low mobility, low complexity

**6 Features**:
- `mean(activity) = 25.0`: Overall moderate variation (hot spot raises average)
- `std(activity) = 15.0`: High variability (some columns very different)
- `mean(mobility) = 0.05`: Overall low rate of change
- `std(mobility) = 0.10`: High variability (middle columns change rapidly)
- `mean(complexity) = 0.08`: Overall low complexity
- `std(complexity) = 0.15`: High variability (middle columns are complex)

**Model learns**: High `std(activity)` and `std(mobility)` → indicates localized hot spot → High criticality

---

## ✅ Summary

| Step | Input | Process | Output |
|------|-------|---------|--------|
| **1. Hjorth Parameters** | 160 signals | Compute 3 params per signal | 480 parameters (160×3) |
| **2. Aggregation** | 480 parameters | Mean and std of each type | 6 features |

**Formula**:
```
6 features = [
    mean(160 activity values),
    std(160 activity values),
    mean(160 mobility values),
    std(160 mobility values),
    mean(160 complexity values),
    std(160 complexity values)
]
```

**Why it works**: Mean captures overall behavior, std captures variability - together they summarize all 480 parameters into 6 meaningful features that the model can learn from effectively.


