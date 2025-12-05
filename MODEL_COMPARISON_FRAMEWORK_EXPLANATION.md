# What model_comparison_framework.py Does

Complete explanation of the model comparison framework script.

---

## 🎯 Main Purpose

**Automatically tests multiple machine learning models** on your busbar heat detection dataset and **identifies the best performing model**.

---

## 🔄 What It Does Step-by-Step

### Step 1: Loads Your Dataset

```python
# Reads CSV file with image paths and labels
df = pd.read_csv(csv_path)

# Extracts 6-D Hjorth features from all images
for each image:
    features = extract_6D_features(image)
    X_list.append(features)
    y_reg.append(criticality_score)
```

**Result**: 
- `X`: Feature matrix (n_samples × 6 features)
- `y_reg`: Criticality scores (0-1)
- `y_cls`: Load categories (Low/Medium/High)

### Step 2: Splits Data

```python
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2)
```

**Why**: Same split for all models = fair comparison

### Step 3: Tests Multiple Models

**Automatically tests 10-12 different models**:

1. **RandomForest** (current model)
2. **GradientBoosting**
3. **ExtraTrees**
4. **AdaBoost**
5. **DecisionTree**
6. **Ridge** (linear)
7. **Lasso** (linear)
8. **ElasticNet** (linear)
9. **SVR** (Support Vector Regression)
10. **MLP** (Neural Network)
11. **XGBoost** (if installed)
12. **LightGBM** (if installed)

### Step 4: Trains Each Model

For each model:

```python
# Create pipeline with StandardScaler
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Model())
])

# Train on training data
pipeline.fit(X_train, y_train)

# Measure training time
train_time = time taken
```

### Step 5: Evaluates Each Model

For each model, computes:

**Regression Metrics**:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score** (Coefficient of Determination)
- **CV MAE** (Cross-Validation MAE)

**Classification Metrics**:
- **Accuracy** (from criticality → class)
- **Precision**
- **Recall**
- **F1-Score**

**Performance Metrics**:
- **Training Time** (seconds)
- **Inference Time** (milliseconds per prediction)

### Step 6: Cross-Validation

```python
# 5-fold cross-validation
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
cv_mae = mean(cv_scores)
cv_std = std(cv_scores)
```

**Why**: Provides robust performance estimate

### Step 7: Creates Comparison Table

Saves CSV with all metrics:

```csv
Model,Test_Accuracy,Test_R2,Test_MAE,Test_RMSE,CV_MAE,Train_Time_s,Inference_Time_ms
XGBoost,0.9234,0.9967,0.0123,0.0156,0.0456,12.34,1.23
RandomForest,0.9090,0.9952,0.0176,0.0243,0.0679,8.12,0.89
...
```

### Step 8: Generates Visualizations

**Plot 1: Comprehensive Comparison** (`model_comparison_comprehensive.png`)
- 9 panels showing:
  1. Accuracy comparison (bar chart)
  2. R² comparison (bar chart)
  3. MAE comparison (bar chart)
  4. Inference speed (bar chart)
  5. Training time (bar chart)
  6. F1-Score (bar chart)
  7. Accuracy vs R² (scatter)
  8. MAE vs Speed (scatter)
  9. Top 10 models table

**Plot 2: Detailed Metrics** (`model_comparison_detailed.png`)
- 4 panels:
  1. Regression metrics (R², MAE, RMSE)
  2. Classification metrics (Accuracy, Precision, Recall)
  3. CV MAE comparison
  4. F1-Score comparison

### Step 9: Identifies Best Model

**Weighted Scoring System**:

```python
weighted_score = (
    0.4 × accuracy +
    0.3 × R² +
    0.2 × (1 - MAE) +
    0.1 × speed
)
```

**Selects model with highest weighted score**

### Step 10: Saves Results

**Files Created**:
1. `model_comparison_results.csv` - Complete metrics table
2. `model_comparison_comprehensive.png` - 9-panel visualization
3. `model_comparison_detailed.png` - Detailed metrics
4. `best_model_summary.json` - Best model info

---

## 📊 Example Output

### Console Output

```
======================================================================
Loading Dataset and Extracting Features
======================================================================

Dataset loaded:
  Training: 44 samples
  Test: 11 samples
  Features: 6

======================================================================
SYSTEMATIC MODEL COMPARISON
======================================================================

Testing 12 models...

======================================================================
Evaluating: RandomForest
======================================================================
  Running 5-fold cross-validation...
  Training time: 1.234s
  CV MAE: 0.0679 ± 0.0301
  Test Accuracy: 0.9090
  Test R²: 0.9952
  Test MAE: 0.0176
  Inference time: 0.89ms

======================================================================
Evaluating: XGBoost
======================================================================
  ...
  Test Accuracy: 0.9234
  Test R²: 0.9967
  ...

======================================================================
BEST MODEL IDENTIFIED
======================================================================

Model: XGBoost
  Accuracy: 0.9234
  R² Score: 0.9967
  MAE: 0.0123
  RMSE: 0.0156
  F1-Score: 0.9201
  Training Time: 12.34s
  Inference Time: 1.23ms
  Weighted Score: 0.9234
```

### CSV Output

| Model | Test_Accuracy | Test_R2 | Test_MAE | Test_RMSE | CV_MAE | Train_Time_s | Inference_Time_ms |
|-------|---------------|---------|----------|-----------|--------|---------------|-------------------|
| XGBoost | 0.9234 | 0.9967 | 0.0123 | 0.0156 | 0.0456 | 12.34 | 1.23 |
| RandomForest | 0.9090 | 0.9952 | 0.0176 | 0.0243 | 0.0679 | 8.12 | 0.89 |
| LightGBM | 0.9156 | 0.9961 | 0.0134 | 0.0189 | 0.0523 | 5.67 | 0.78 |
| ... | ... | ... | ... | ... | ... | ... | ... |

---

## 🔑 Key Features

### 1. Automated Testing

- **No manual coding** - Just run the script
- **Tests all models** automatically
- **Consistent evaluation** - Same data, same metrics

### 2. Comprehensive Metrics

- **Regression**: MAE, RMSE, R², CV MAE
- **Classification**: Accuracy, Precision, Recall, F1
- **Performance**: Training time, Inference time

### 3. Visual Comparison

- **Easy to understand** - Visual charts
- **Quick comparison** - See all models at once
- **Ranked results** - Best models at top

### 4. Objective Selection

- **Weighted scoring** - Considers multiple factors
- **No bias** - Same evaluation for all
- **Reproducible** - Same random seed

### 5. Production Ready

- **Saves best model** - Can be used directly
- **Complete metrics** - All information saved
- **Documentation** - JSON summary included

---

## 🎯 Use Cases

### Research

- **Compare models** systematically
- **Find best model** for your data
- **Document findings** for papers

### Production

- **Select optimal model** for deployment
- **Balance accuracy vs speed**
- **Justify model choice** with metrics

### Optimization

- **Identify improvement opportunities**
- **Test different hyperparameters**
- **Compare model families**

---

## 📋 What You Get

### 1. Complete Metrics Table

**File**: `model_comparison_results.csv`

- All models ranked by performance
- All metrics for each model
- Easy to sort/filter in Excel

### 2. Visual Comparisons

**Files**: 
- `model_comparison_comprehensive.png` (9 panels)
- `model_comparison_detailed.png` (4 panels)

- Quick visual comparison
- Easy to present in reports
- Professional looking charts

### 3. Best Model Summary

**File**: `best_model_summary.json`

```json
{
  "best_model": "XGBoost",
  "best_accuracy": 0.9234,
  "best_r2": 0.9967,
  "best_mae": 0.0123,
  "total_models_tested": 12,
  "comparison_date": "2025-01-XX..."
}
```

---

## ⚙️ How It Works Internally

### ModelComparator Class

**Main class** that handles everything:

```python
comparator = ModelComparator(
    csv_path="dataset/labels_user_fixed.csv",
    search_roots=["Lowload", "HighLoad"]
)
```

**Methods**:

1. `_load_data()` - Loads CSV and extracts features
2. `_get_all_models()` - Defines all models to test
3. `evaluate_model()` - Trains and evaluates one model
4. `compare_all_models()` - Runs full comparison
5. `_identify_best_model()` - Finds best using weighted score
6. `_create_comparison_plots()` - Generates visualizations

### Evaluation Process

For each model:

```python
1. Create Pipeline (StandardScaler + Model)
2. Train on X_train, y_train
3. Measure training time
4. Run 5-fold cross-validation
5. Predict on X_test
6. Compute all metrics
7. Measure inference time
8. Store results
```

### Best Model Selection

```python
# Normalize all metrics to [0, 1]
norm_accuracy = (accuracy - min) / (max - min)
norm_r2 = (r2 - min) / (max - min)
norm_mae = 1 - (mae - min) / (max - min)  # Inverted (lower is better)
norm_speed = 1 - (time - min) / (max - min)  # Inverted

# Weighted combination
weighted_score = (
    0.4 × norm_accuracy +
    0.3 × norm_r2 +
    0.2 × norm_mae +
    0.1 × norm_speed
)

# Best = highest weighted score
```

---

## 🚀 Usage Example

### Basic Usage

```bash
python model_comparison_framework.py
```

Uses defaults:
- CSV: `dataset/labels_3class.csv`
- Roots: `["Low load", "HighLoad", "dataset"]`
- Output: `model_comparison/`

### Custom Usage

```bash
python model_comparison_framework.py \
    --csv "dataset/labels_user_fixed.csv" \
    --roots "Lowload" "HighLoad" \
    --output_dir "my_comparison" \
    --low_threshold 0.33 \
    --medium_threshold 0.67
```

---

## ⏱️ Runtime

**Typical execution time**:

- **55 samples**: 2-5 minutes
- **1000 samples**: 10-30 minutes
- **5000 samples**: 30-60 minutes

**Depends on**:
- Number of models (10-12)
- Dataset size
- CPU speed
- Model complexity

---

## 📊 Output Structure

```
model_comparison/
├── model_comparison_results.csv          # Metrics table
├── model_comparison_comprehensive.png     # 9-panel plot
├── model_comparison_detailed.png         # 4-panel plot
└── best_model_summary.json               # Best model info
```

---

## ✅ Summary

**What the script does**:

1. ✅ **Loads your dataset** and extracts 6-D features
2. ✅ **Tests 10-12 different models** automatically
3. ✅ **Evaluates each model** on same test set
4. ✅ **Computes comprehensive metrics** (accuracy, R², MAE, speed)
5. ✅ **Creates visual comparisons** (charts and plots)
6. ✅ **Identifies best model** using weighted scoring
7. ✅ **Saves all results** (CSV, plots, JSON)

**Result**: You get a **complete comparison** showing which model performs best for your specific use case!

---

## 🎓 Key Benefits

1. **Saves time** - No manual coding for each model
2. **Fair comparison** - Same data, same evaluation
3. **Comprehensive** - All metrics, not just one
4. **Visual** - Easy to understand results
5. **Objective** - Weighted scoring, no bias
6. **Reproducible** - Same results every time

**Bottom line**: Run this script to **systematically find the best model** for your busbar heat detection task! 🎯

