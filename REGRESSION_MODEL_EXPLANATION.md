# How the Regression Model Uses 6-D Feature Vector

This document explains how the RandomForest regressor processes the 6-D feature vector to predict criticality scores.

---

## 🔄 Complete Flow

```
6-D Feature Vector
    ↓
[1] StandardScaler (Normalization)
    ↓
[2] RandomForest Regressor (300 trees)
    ↓
Criticality Score (0.0 - 1.0)
```

---

## 📊 Step 1: Feature Normalization (StandardScaler)

### What It Does

**Location**: `busbar/model_criticality_based.py`, lines 34-37

```python
self.reg = Pipeline([
    ("scaler", StandardScaler()),  # Step 1: Normalize features
    ("rf", RandomForestRegressor(...))  # Step 2: Predict
])
```

### Why Normalization is Required

**Problem**: The 6 features have very different scales:
- `mean(activity)` might be: 25.0 (large values)
- `std(activity)` might be: 15.0 (large values)
- `mean(mobility)` might be: 0.05 (small values)
- `std(mobility)` might be: 0.10 (small values)
- `mean(complexity)` might be: 0.08 (small values)
- `std(complexity)` might be: 0.15 (small values)

**Solution**: StandardScaler normalizes all features to have:
- **Mean = 0**
- **Standard Deviation = 1**

### How StandardScaler Works

```python
# For each feature:
normalized_feature = (feature - mean) / std

# Example:
# Original: mean(activity) = 25.0
# Training data mean = 20.0, std = 10.0
# Normalized: (25.0 - 20.0) / 10.0 = 0.5

# Original: mean(mobility) = 0.05
# Training data mean = 0.03, std = 0.02
# Normalized: (0.05 - 0.03) / 0.02 = 1.0
```

**Result**: All 6 features are on the same scale, making it easier for the model to learn.

---

## 🌳 Step 2: RandomForest Regressor

### Model Architecture

**Location**: `busbar/model_criticality_based.py`, lines 34-37

```python
RandomForestRegressor(
    n_estimators=300,      # 300 decision trees
    max_depth=None,         # No depth limit (grows fully)
    random_state=42        # For reproducibility
)
```

### How RandomForest Works

**RandomForest** is an **ensemble** of 300 decision trees. Each tree makes a prediction, and the final prediction is the **average** of all 300 tree predictions.

#### Individual Decision Tree

Each tree learns rules like:

```
IF mean(activity) > 0.5 AND std(activity) > 1.0:
    THEN criticality = 0.85
ELSE IF mean(mobility) < 0.2:
    THEN criticality = 0.15
ELSE:
    THEN criticality = 0.50
```

#### RandomForest Ensemble

```
Tree 1 predicts: 0.82
Tree 2 predicts: 0.85
Tree 3 predicts: 0.80
...
Tree 300 predicts: 0.83

Final prediction = (0.82 + 0.85 + 0.80 + ... + 0.83) / 300 = 0.83
```

### How Trees Learn from 6-D Features

Each tree learns **splitting rules** based on the 6 features:

**Example Splits**:
1. `IF mean(activity) > 25.0` → Split left/right
2. `IF std(activity) > 15.0` → Split left/right
3. `IF mean(mobility) > 0.05` → Split left/right
4. `IF std(mobility) > 0.10` → Split left/right
5. `IF mean(complexity) > 0.08` → Split left/right
6. `IF std(complexity) > 0.15` → Split left/right

**Tree Structure** (simplified):
```
Root: mean(activity) > 25.0?
├─ Yes → std(activity) > 15.0?
│   ├─ Yes → mean(mobility) > 0.05?
│   │   ├─ Yes → Criticality = 0.85 (High Load)
│   │   └─ No → Criticality = 0.60 (Medium Load)
│   └─ No → Criticality = 0.40 (Medium Load)
└─ No → Criticality = 0.15 (Low Load)
```

### Feature Importance

RandomForest automatically computes which features are most important:

**Typical Importance** (from training):
- `mean(activity)`: 87.5% (most important!)
- `std(activity)`: 5.0%
- `mean(complexity)`: 3.0%
- `mean(mobility)`: 2.5%
- `std(mobility)`: 1.5%
- `std(complexity)`: 0.5%

**Interpretation**: The model relies most on `mean(activity)` to predict criticality.

---

## 🎯 Complete Prediction Process

### Input: 6-D Feature Vector

```python
features = [
    25.0,   # mean(activity)
    15.0,   # std(activity)
    0.05,   # mean(mobility)
    0.10,   # std(mobility)
    0.08,   # mean(complexity)
    0.15    # std(complexity)
]
```

### Step 1: Normalize

```python
# StandardScaler transforms features
normalized = [
    0.5,    # (25.0 - 20.0) / 10.0
    1.0,    # (15.0 - 10.0) / 5.0
    1.0,    # (0.05 - 0.03) / 0.02
    1.0,    # (0.10 - 0.05) / 0.05
    1.0,    # (0.08 - 0.05) / 0.03
    1.0     # (0.15 - 0.10) / 0.05
]
```

### Step 2: RandomForest Prediction

```python
# Each of 300 trees makes a prediction
predictions = []
for tree in random_forest.trees:
    pred = tree.predict(normalized_features)
    predictions.append(pred)

# Average all predictions
criticality = mean(predictions) = 0.83
```

### Step 3: Clip to [0, 1]

```python
# busbar/model_criticality_based.py, line 52
criticality = np.clip(criticality, 0.0, 1.0)  # Ensure valid range
```

### Output: Criticality Score

```python
criticality = 0.83  # High criticality
```

---

## 📚 Training Process

### How the Model Learns

**Location**: `train_criticality_based.py`, lines 39-47

```python
# Training data
X_train = [
    [25.0, 15.0, 0.05, 0.10, 0.08, 0.15],  # Image 1 features
    [10.0, 5.0, 0.02, 0.05, 0.03, 0.08],  # Image 2 features
    [40.0, 20.0, 0.10, 0.15, 0.12, 0.20], # Image 3 features
    ...
]

y_train = [
    0.85,  # High Load (criticality)
    0.15,  # Low Load (criticality)
    0.90,  # High Load (criticality)
    ...
]

# Train model
model.fit(X_train, y_train)
```

### What Happens During Training

1. **StandardScaler learns** mean and std of each feature from training data
2. **RandomForest learns** splitting rules:
   - Which features to use for splits
   - What threshold values to use
   - What criticality value to predict at each leaf

3. **300 trees are trained** on different random subsets of data (bootstrap sampling)
4. **Each tree sees different features** (random feature selection at each split)

### Training Example

**Training Sample**:
```
Features: [25.0, 15.0, 0.05, 0.10, 0.08, 0.15]
True Criticality: 0.85
```

**Tree Learning**:
```
Tree learns:
- When mean(activity) > 20.0 AND std(activity) > 12.0
- Then predict criticality ≈ 0.85
```

**After Training**:
- Model has learned patterns like:
  - High `mean(activity)` + High `std(activity)` → High criticality
  - Low `mean(activity)` + Low `std(activity)` → Low criticality
  - High `std(mobility)` → Medium-High criticality

---

## 🔍 Real-World Example

### Input Image: Busbar with Hot Spot

**6-D Features Extracted**:
```python
features = [
    30.0,   # mean(activity) - high (hot spot increases average)
    18.0,   # std(activity) - high (variability due to hot spot)
    0.08,   # mean(mobility) - moderate
    0.12,   # std(mobility) - high (some columns change rapidly)
    0.10,   # mean(complexity) - moderate
    0.18    # std(complexity) - high (complex patterns in middle)
]
```

### Model Processing

**1. Normalization**:
```python
normalized = StandardScaler.transform(features)
# All features scaled to similar ranges
```

**2. RandomForest Prediction**:
```python
# Tree 1: Sees high mean(activity) and high std(activity) → predicts 0.88
# Tree 2: Sees high std(mobility) → predicts 0.85
# Tree 3: Sees high std(complexity) → predicts 0.82
# ... (297 more trees)
# Tree 300: Predicts 0.86

# Average: (0.88 + 0.85 + 0.82 + ... + 0.86) / 300 = 0.85
```

**3. Output**:
```python
criticality = 0.85  # High criticality
load_category = "High Load"  # Derived from criticality
```

---

## 🎓 Key Concepts

### Why RandomForest?

1. **Robust**: Works well with small datasets
2. **Non-linear**: Can learn complex patterns
3. **Feature importance**: Automatically identifies important features
4. **No overfitting**: Ensemble reduces overfitting risk
5. **Interpretable**: Can see which features matter most

### Why 300 Trees?

- **More trees** = More stable predictions
- **300 trees** = Good balance between accuracy and speed
- **Diminishing returns**: More than 300 trees doesn't help much

### Why StandardScaler?

- **Equal importance**: All features treated equally
- **Faster training**: Normalized features train faster
- **Better convergence**: Gradient-based methods work better

---

## 📊 Model Performance

### Training Metrics

From `train_criticality_based.py`, lines 89-97:

```python
# Evaluate on test set
y_reg_pred = model.predict_criticality(X_test)

# Metrics
mae = mean_absolute_error(y_reg_test, y_reg_pred)  # 0.0176
mse = mean_squared_error(y_reg_test, y_reg_pred)   # 0.0006
r2 = r2_score(y_reg_test, y_reg_pred)              # 0.9952
```

**Performance**:
- **MAE**: 0.0176 (very low error!)
- **R²**: 0.9952 (99.52% variance explained!)
- **Accuracy**: 90.9% (classification from criticality)

---

## ✅ Summary

### The Complete Flow

```
6-D Feature Vector
    ↓
StandardScaler (Normalize: mean=0, std=1)
    ↓
RandomForest Regressor (300 trees)
    ├─ Tree 1: Predicts based on feature splits
    ├─ Tree 2: Predicts based on feature splits
    ├─ ...
    └─ Tree 300: Predicts based on feature splits
    ↓
Average of 300 predictions
    ↓
Criticality Score (0.0 - 1.0)
```

### Key Points

1. **6 features** are normalized to same scale
2. **300 trees** each learn different patterns
3. **Final prediction** is average of all tree predictions
4. **Model learns** which features are important (mean(activity) is most important)
5. **High accuracy**: 90.9% classification, 99.52% R² for regression

The model effectively learns the mapping: **6-D features → Criticality score (0-1)**


