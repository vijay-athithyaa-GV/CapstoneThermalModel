# Systematic Model Comparison Guide

Complete guide for finding the best model for busbar heat detection through systematic testing and evaluation.

---

## 🎯 Overview

This guide provides a **systematic framework** to:
1. Test multiple model types
2. Evaluate them consistently
3. Compare performance metrics
4. Identify the best model for your use case

---

## 🚀 Quick Start

### Step 1: Run Model Comparison

```bash
python model_comparison_framework.py \
    --csv "dataset/labels_user_fixed.csv" \
    --roots "Lowload" "HighLoad" \
    --output_dir "model_comparison"
```

### Step 2: Review Results

Results are saved to `model_comparison/`:
- `model_comparison_results.csv` - Detailed metrics table
- `model_comparison_comprehensive.png` - Visual comparison
- `model_comparison_detailed.png` - Detailed metrics
- `best_model_summary.json` - Best model identification

---

## 📊 Models Tested

The framework automatically tests:

### Tree-Based Models
1. **RandomForest** (current)
2. **GradientBoosting**
3. **ExtraTrees**
4. **AdaBoost**
5. **DecisionTree**

### Linear Models
6. **Ridge Regression**
7. **Lasso Regression**
8. **ElasticNet**

### Other Models
9. **SVR** (Support Vector Regression)
10. **MLP** (Neural Network)

### Advanced (if installed)
11. **XGBoost** (if `pip install xgboost`)
12. **LightGBM** (if `pip install lightgbm`)

---

## 📈 Evaluation Metrics

Each model is evaluated on:

### Regression Metrics
- **MAE** (Mean Absolute Error) - Lower is better
- **RMSE** (Root Mean Squared Error) - Lower is better
- **R² Score** (Coefficient of Determination) - Higher is better (max=1.0)
- **CV MAE** (Cross-Validation MAE) - Robust estimate

### Classification Metrics
- **Accuracy** - Overall correctness
- **Precision** - Of predicted High Load, how many are actually High?
- **Recall** - Of actual High Load, how many did we catch?
- **F1-Score** - Harmonic mean of precision and recall

### Performance Metrics
- **Training Time** - How long to train
- **Inference Time** - How long per prediction

---

## 🔍 How It Works

### 1. Data Loading
- Loads CSV with image paths and labels
- Extracts 6-D Hjorth features from all images
- Creates train/test split (80/20)

### 2. Model Training
- Trains each model with same data
- Uses StandardScaler for normalization
- 5-fold cross-validation for robust estimates

### 3. Evaluation
- Tests on same test set
- Computes all metrics consistently
- Measures training and inference time

### 4. Comparison
- Creates visualizations
- Ranks models by performance
- Identifies best model using weighted scoring

### 5. Best Model Selection

**Weighted Scoring** (adjustable):
- Accuracy: 40%
- R² Score: 30%
- MAE: 20%
- Speed: 10%

**Formula**:
```
weighted_score = 0.4×accuracy + 0.3×r2 + 0.2×(1-mae) + 0.1×speed
```

---

## 📊 Understanding Results

### CSV Results Table

Columns in `model_comparison_results.csv`:

| Column | Meaning | Best Value |
|--------|---------|------------|
| `Test_Accuracy` | Classification accuracy | Higher |
| `Test_R2` | Regression fit quality | Higher (max=1.0) |
| `Test_MAE` | Average prediction error | Lower |
| `Test_RMSE` | Prediction error magnitude | Lower |
| `Test_F1` | Balanced classification score | Higher |
| `CV_MAE` | Cross-validation error | Lower |
| `Train_Time_s` | Training duration | Lower |
| `Inference_Time_ms` | Prediction speed | Lower |

### Visualizations

**Comprehensive Plot** (`model_comparison_comprehensive.png`):
- 9 panels showing all metrics
- Easy visual comparison
- Top 10 models table

**Detailed Plot** (`model_comparison_detailed.png`):
- Regression metrics comparison
- Classification metrics comparison
- CV MAE and F1-Score

---

## 🎯 Interpreting Results

### Best Model Criteria

**For Accuracy**:
- Look for highest `Test_Accuracy`
- Usually: XGBoost, LightGBM, or RandomForest

**For Regression Quality**:
- Look for highest `Test_R2` (closest to 1.0)
- Usually: XGBoost, GradientBoosting, or RandomForest

**For Speed**:
- Look for lowest `Inference_Time_ms`
- Usually: Linear models (Ridge, Lasso) or DecisionTree

**For Balance**:
- Use weighted score (automatically computed)
- Considers accuracy, R², MAE, and speed

### Example Interpretation

```
Best Model: XGBoost
  Accuracy: 0.9234
  R²: 0.9967
  MAE: 0.0123
  Inference: 1.2ms
```

**Interpretation**:
- **92.34% accuracy** - Excellent classification
- **R² = 0.9967** - Nearly perfect regression fit
- **MAE = 0.0123** - Very low error (1.23% average)
- **1.2ms inference** - Very fast

**Verdict**: XGBoost is the best overall model!

---

## 🔧 Customizing the Comparison

### Add Your Own Models

Edit `model_comparison_framework.py`, in `_get_all_models()`:

```python
models["YourModel"] = {
    "model": YourRegressor(
        param1=value1,
        param2=value2
    ),
    "color": "red"
}
```

### Adjust Weights

Edit `_identify_best_model()`:

```python
weights = {
    "accuracy": 0.5,  # Increase if accuracy is most important
    "r2": 0.3,
    "mae": 0.15,
    "speed": 0.05     # Decrease if speed is less important
}
```

### Test Different Hyperparameters

Create multiple versions:

```python
models["RandomForest_500"] = {
    "model": RandomForestRegressor(n_estimators=500, ...),
    "color": "steelblue"
}
models["RandomForest_1000"] = {
    "model": RandomForestRegressor(n_estimators=1000, ...),
    "color": "darkblue"
}
```

---

## 📋 Step-by-Step Research Process

### Phase 1: Baseline Comparison

1. **Run initial comparison**:
   ```bash
   python model_comparison_framework.py --csv "dataset/labels_user_fixed.csv"
   ```

2. **Review results**:
   - Check `model_comparison_results.csv`
   - Identify top 3-5 models

3. **Analyze patterns**:
   - Which model types perform best?
   - Are there trade-offs (accuracy vs speed)?

### Phase 2: Hyperparameter Tuning

1. **For top models**, test different hyperparameters:
   - RandomForest: n_estimators=[300, 500, 1000]
   - XGBoost: learning_rate=[0.05, 0.1, 0.15]
   - Max depth: [6, 10, 15, 20]

2. **Create variants** in the comparison script

3. **Re-run comparison** to find best hyperparameters

### Phase 3: Ensemble Testing

1. **Test ensemble models**:
   - VotingRegressor (average of multiple models)
   - StackingRegressor (meta-learner)

2. **Compare** ensemble vs single models

### Phase 4: Final Selection

1. **Consider all factors**:
   - Accuracy
   - Speed
   - Model size
   - Interpretability
   - Deployment requirements

2. **Choose best model** for your specific use case

---

## 🎓 Best Practices

### 1. Consistent Evaluation

- ✅ Use same train/test split for all models
- ✅ Use same cross-validation folds
- ✅ Use same evaluation metrics

### 2. Multiple Metrics

- ✅ Don't rely on single metric
- ✅ Consider accuracy, R², MAE, speed
- ✅ Use weighted scoring for balanced view

### 3. Statistical Significance

- ✅ Use cross-validation for robust estimates
- ✅ Check standard deviations (CV_MAE_Std)
- ✅ Run multiple times if needed

### 4. Real-World Considerations

- ✅ Consider inference speed for production
- ✅ Consider model size for deployment
- ✅ Consider training time for updates

---

## 📊 Example Workflow

### Week 1: Initial Comparison

```bash
# Day 1: Run baseline comparison
python model_comparison_framework.py

# Day 2-3: Analyze results
# Review CSV and plots
# Identify top 5 models

# Day 4-5: Test hyperparameters
# Modify script to test different n_estimators, max_depth, etc.
# Re-run comparison
```

### Week 2: Deep Dive

```bash
# Day 1-2: Focus on top 3 models
# Create detailed hyperparameter grids
# Use GridSearchCV for each

# Day 3-4: Test ensembles
# Combine top models
# Compare ensemble vs single

# Day 5: Final evaluation
# Test on separate validation set
# Compare all final models
```

### Week 3: Production Readiness

```bash
# Day 1-2: Optimize best model
# Fine-tune hyperparameters
# Test edge cases

# Day 3-4: Deployment testing
# Test inference speed
# Test model size
# Test on production-like data

# Day 5: Documentation
# Document best model
# Create deployment guide
```

---

## 🔬 Advanced: Hyperparameter Tuning

### Grid Search for Best Model

After identifying best model type, use GridSearchCV:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

# Example: Tune XGBoost
param_grid = {
    'model__n_estimators': [300, 500, 1000],
    'model__max_depth': [4, 6, 8],
    'model__learning_rate': [0.05, 0.1, 0.15]
}

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", XGBRegressor())
])

grid_search = GridSearchCV(
    pipeline, param_grid, cv=5,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

grid_search.fit(X_train, y_reg_train)
best_model = grid_search.best_estimator_
```

---

## 📈 Expected Results

### Typical Performance Ranges

| Model Type | Accuracy | R² | MAE | Speed |
|------------|----------|----|----|-------|
| **RandomForest** | 90-92% | 0.99-0.995 | 0.015-0.020 | Fast |
| **XGBoost** | 92-95% | 0.995-0.998 | 0.010-0.015 | Fast |
| **LightGBM** | 91-94% | 0.995-0.997 | 0.012-0.018 | Very Fast |
| **GradientBoosting** | 91-93% | 0.994-0.996 | 0.013-0.018 | Medium |
| **SVR** | 88-92% | 0.99-0.995 | 0.015-0.025 | Slow |
| **Linear Models** | 75-85% | 0.90-0.95 | 0.030-0.050 | Very Fast |

---

## ✅ Summary

### Quick Checklist

- [ ] Run `model_comparison_framework.py`
- [ ] Review `model_comparison_results.csv`
- [ ] Check visualizations
- [ ] Identify top 3 models
- [ ] Tune hyperparameters for top models
- [ ] Re-run comparison
- [ ] Select best model based on your priorities
- [ ] Document findings

### Key Files

- **`model_comparison_framework.py`** - Main comparison script
- **`model_comparison_results.csv`** - Detailed metrics
- **`best_model_summary.json`** - Best model info
- **Comparison plots** - Visual results

### Next Steps

1. Run the comparison framework
2. Analyze results
3. Tune hyperparameters for best models
4. Select final model
5. Deploy and monitor

---

**Happy model hunting!** 🎯

