# Scaling Model for 1000+ Data Samples

This document explains whether and how to extend/modify the model when using 1000+ training samples instead of the current 55 images.

---

## 🎯 Short Answer

**You DON'T need to extend the model architecture**, but you **SHOULD consider**:
1. ✅ **Increase number of trees** (300 → 500-1000)
2. ✅ **Adjust train/test split** (maybe 70/30 for more test data)
3. ✅ **Add regularization** (limit max_depth)
4. ✅ **Consider XGBoost/LightGBM** (better for larger datasets)
5. ❌ **No need to change feature extraction** (6-D features work fine)

---

## 📊 Current Model vs Large Dataset

### Current Configuration

**Training Data**: 55 images
**Model**: RandomForest (300 trees, unlimited depth)
**Performance**: 90.9% accuracy, R² = 0.9952

### With 1000+ Samples

**Training Data**: 1000+ images
**Model Capacity**: Can handle it, but optimizations help
**Expected Performance**: Similar or better accuracy

---

## 🔧 Recommended Changes

### Option 1: Increase Number of Trees (Recommended)

**Why**: More trees = better generalization with more data

**Current**:
```python
RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42)
```

**Recommended for 1000+ samples**:
```python
RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)
# Or even:
RandomForestRegressor(n_estimators=1000, max_depth=None, random_state=42)
```

**Benefits**:
- ✅ Better accuracy (usually +1-3%)
- ✅ More robust predictions
- ✅ Better handles data diversity

**Trade-offs**:
- ⚠️ Larger model size (~2-4 MB instead of 1.22 MB)
- ⚠️ Slightly slower training (but still fast)
- ⚠️ Slightly slower inference (but still < 5 ms)

**Recommendation**: **Use 500-1000 trees** for 1000+ samples

---

### Option 2: Limit Tree Depth (Prevent Overfitting)

**Why**: With more data, deeper trees might overfit

**Current**:
```python
max_depth=None  # Unlimited depth
```

**Recommended for 1000+ samples**:
```python
RandomForestRegressor(n_estimators=500, max_depth=20, random_state=42)
# Or:
RandomForestRegressor(n_estimators=500, max_depth=15, random_state=42)
```

**Benefits**:
- ✅ Prevents overfitting
- ✅ Faster training
- ✅ Smaller model size
- ✅ More generalizable

**How to choose depth**:
- Start with `max_depth=20`
- Use cross-validation to tune
- Typical range: 10-25

---

### Option 3: Switch to XGBoost (Best for Large Datasets)

**Why**: XGBoost often performs better with more data

**Current**:
```python
RandomForestRegressor(n_estimators=300)
```

**Recommended for 1000+ samples**:
```python
from xgboost import XGBRegressor

XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
```

**Benefits**:
- ✅ Often 2-5% better accuracy
- ✅ Better handles large datasets
- ✅ Built-in regularization
- ✅ Faster training

**Trade-offs**:
- ⚠️ Slightly larger model (~2-3 MB)
- ⚠️ More hyperparameters to tune

**Recommendation**: **Try XGBoost** - likely best for 1000+ samples

---

### Option 4: Use LightGBM (Fastest for Large Datasets)

**Why**: Very fast and accurate for large datasets

**Recommended**:
```python
from lightgbm import LGBMRegressor

LGBMRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    verbose=-1
)
```

**Benefits**:
- ✅ Fastest training
- ✅ Good accuracy
- ✅ Memory efficient
- ✅ Handles large datasets well

---

## 📈 Expected Performance Improvements

### With 1000+ Samples

| Metric | Current (55 samples) | With 1000+ samples |
|--------|---------------------|-------------------|
| **Accuracy** | 90.9% | 92-95% (expected) |
| **R² Score** | 0.9952 | 0.996-0.998 (expected) |
| **MAE** | 0.0176 | 0.010-0.015 (expected) |
| **Generalization** | Good | Better |
| **Robustness** | Good | Excellent |

**Why better?**
- More diverse training data
- Better coverage of edge cases
- More robust feature learning

---

## 🔄 Modified Training Code

### Updated Model Class

**File**: `busbar/model_criticality_based.py`

```python
class CriticalityBasedModel:
    def __init__(self, random_state: int = 42, 
                 low_threshold: float = 0.33,
                 medium_threshold: float = 0.67,
                 n_estimators: int = 500,  # Increased from 300
                 max_depth: int = 20):     # Limited depth
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.reg = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state
            ))
        ])
```

### Updated Training Script

**File**: `train_criticality_based.py`

```python
# For 1000+ samples, use:
model = CriticalityBasedModel(
    random_state=random_state,
    low_threshold=low_threshold,
    medium_threshold=medium_threshold,
    n_estimators=500,  # Increased
    max_depth=20       # Limited
)
```

---

## 🎯 Recommended Configuration by Dataset Size

### Small Dataset (50-200 samples)
```python
RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42
)
```
**Size**: ~1.2 MB

### Medium Dataset (200-500 samples)
```python
RandomForestRegressor(
    n_estimators=500,
    max_depth=20,
    random_state=42
)
```
**Size**: ~2 MB

### Large Dataset (500-2000 samples) ⭐ RECOMMENDED
```python
# Option A: RandomForest
RandomForestRegressor(
    n_estimators=1000,
    max_depth=15,
    random_state=42
)

# Option B: XGBoost (BETTER)
XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
```
**Size**: ~3-4 MB

### Very Large Dataset (2000+ samples)
```python
# XGBoost or LightGBM
XGBRegressor(
    n_estimators=1000,
    max_depth=8,
    learning_rate=0.05,
    random_state=42
)
```
**Size**: ~5-8 MB

---

## 🔍 What You DON'T Need to Change

### ✅ Keep These As-Is

1. **Feature Extraction** (6-D Hjorth parameters)
   - Works perfectly with any dataset size
   - No changes needed

2. **Preprocessing Pipeline**
   - Image → Temperature → Signals → Hjorth → 6-D features
   - Scales well

3. **StandardScaler**
   - Works with any dataset size
   - No changes needed

4. **Model Architecture** (Pipeline structure)
   - Same structure works fine
   - Just adjust hyperparameters

---

## 📊 Training Time Comparison

### Current (55 samples, 300 trees)
- **Training time**: ~1-2 seconds
- **Inference time**: < 1 ms

### With 1000+ samples

**RandomForest (500 trees)**:
- **Training time**: ~10-30 seconds
- **Inference time**: < 2 ms

**XGBoost (500 trees)**:
- **Training time**: ~5-15 seconds
- **Inference time**: < 1 ms

**LightGBM (500 trees)**:
- **Training time**: ~3-10 seconds
- **Inference time**: < 1 ms

**All are still very fast!**

---

## 🎓 Best Practices for 1000+ Samples

### 1. Data Splitting

**Current**: 80/20 train/test
**Recommended for 1000+**: 70/30 or 75/25
- More test data = better evaluation
- More training data = better model

### 2. Cross-Validation

**Current**: 5-fold CV
**Recommended**: Keep 5-fold (or use 10-fold for more robust estimate)

### 3. Hyperparameter Tuning

**Add grid search**:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'rf__n_estimators': [300, 500, 1000],
    'rf__max_depth': [10, 15, 20, None]
}

grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_absolute_error')
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
```

### 4. Early Stopping (for XGBoost/LightGBM)

```python
XGBRegressor(
    n_estimators=1000,
    early_stopping_rounds=50,  # Stop if no improvement
    ...
)
```

---

## 💡 Recommended Action Plan

### Step 1: Start with Current Model
- Test with 1000+ samples using current RandomForest (300 trees)
- See baseline performance

### Step 2: Increase Trees
- Try 500 trees, then 1000 trees
- Compare performance

### Step 3: Try XGBoost
- Switch to XGBoost with 500 trees
- Likely best performance

### Step 4: Tune Hyperparameters
- Use grid search or random search
- Optimize n_estimators, max_depth, learning_rate

### Step 5: Evaluate
- Compare all models
- Choose best based on accuracy vs speed trade-off

---

## ✅ Summary

### Do You Need to Extend the Model?

**Answer**: **Not really, but optimizations help**

### Recommended Changes for 1000+ Samples:

1. ✅ **Increase trees**: 300 → 500-1000
2. ✅ **Limit depth**: max_depth=15-20
3. ✅ **Consider XGBoost**: Better for large datasets
4. ✅ **Adjust train/test split**: 70/30 or 75/25
5. ✅ **Add hyperparameter tuning**: Grid search

### What Stays the Same:

- ✅ Feature extraction (6-D Hjorth)
- ✅ Preprocessing pipeline
- ✅ Model structure (Pipeline)
- ✅ StandardScaler

### Expected Results:

- **Accuracy**: 92-95% (vs 90.9% current)
- **Model size**: 2-4 MB (vs 1.22 MB)
- **Training time**: 10-30 seconds (vs 1-2 seconds)
- **Inference time**: < 2 ms (still very fast)

**Bottom line**: Current model can handle 1000+ samples, but increasing trees and trying XGBoost will likely improve performance! 🚀


