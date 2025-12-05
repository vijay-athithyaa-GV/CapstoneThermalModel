"""
Systematic Model Comparison Framework
Tests multiple models and identifies the best one for busbar heat detection
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, f1_score, make_scorer
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor
)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

# Optional: XGBoost and LightGBM
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not available. Install with: pip install lightgbm")

# Optional: CatBoost
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("Warning: CatBoost not available. Install with: pip install catboost")

from busbar.dataset import compute_features_for_row
from busbar.model_criticality_based import CriticalityBasedModel


LABELS = ["Low Load", "Medium Load", "High Load"]


class ModelComparator:
    """Systematic comparison of multiple models"""
    
    def __init__(self, csv_path: str, search_roots: List[str], 
                 low_threshold: float = 0.33, medium_threshold: float = 0.67,
                 random_state: int = 42):
        self.csv_path = csv_path
        self.search_roots = search_roots
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.random_state = random_state
        
        # Load and prepare data
        print("="*70)
        print("Loading Dataset and Extracting Features")
        print("="*70)
        self.X, self.y_reg, self.y_cls = self._load_data()
        
        # Train/test split
        self.X_train, self.X_test, self.y_reg_train, self.y_reg_test = train_test_split(
            self.X, self.y_reg, test_size=0.2, random_state=random_state
        )
        
        # Derive classification for test set
        self.y_cls_test = np.array([
            self._crit_to_class(c) for c in self.y_reg_test
        ])
        
        print(f"\nDataset loaded:")
        print(f"  Training: {len(self.X_train)} samples")
        print(f"  Test: {len(self.X_test)} samples")
        print(f"  Features: {self.X_train.shape[1]}")
    
    def _load_data(self):
        """Load dataset and extract features"""
        df = pd.read_csv(self.csv_path)
        
        # Resolve absolute paths
        def resolve_path(rel_or_name):
            if os.path.isabs(rel_or_name) and os.path.exists(rel_or_name):
                return rel_or_name
            for root in self.search_roots:
                cand = os.path.join(root, rel_or_name)
                if os.path.exists(cand):
                    return cand
            base = os.path.basename(rel_or_name)
            for root in self.search_roots:
                cand = os.path.join(root, base)
                if os.path.exists(cand):
                    return cand
            return rel_or_name
        
        df["abs_path"] = df["filepath"].apply(resolve_path)
        
        # Extract features
        X_list = []
        y_reg = []
        failed = 0
        
        for _, row in df.iterrows():
            try:
                feats = compute_features_for_row(row)
                X_list.append(feats)
                y_reg.append(float(row["criticality"]))
            except Exception as e:
                failed += 1
                continue
        
        if failed > 0:
            print(f"Warning: Skipped {failed} images due to errors")
        
        X = np.vstack(X_list).astype(np.float32)
        y_reg = np.clip(np.array(y_reg, dtype=np.float32), 0.0, 1.0)
        
        # Derive classification
        y_cls = np.array([self._crit_to_class(c) for c in y_reg])
        
        return X, y_reg, y_cls
    
    def _crit_to_class(self, crit):
        """Convert criticality to class"""
        if crit < self.low_threshold:
            return "Low Load"
        elif crit < self.medium_threshold:
            return "Medium Load"
        else:
            return "High Load"
    
    def _get_all_models(self) -> Dict:
        """Define all models to test"""
        models = {}
        
        # Tree-based models
        models["RandomForest"] = {
            "model": RandomForestRegressor(
                n_estimators=300, max_depth=None, random_state=self.random_state
            ),
            "color": "steelblue"
        }
        
        models["GradientBoosting"] = {
            "model": GradientBoostingRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.1, random_state=self.random_state
            ),
            "color": "coral"
        }
        
        models["ExtraTrees"] = {
            "model": ExtraTreesRegressor(
                n_estimators=300, max_depth=None, random_state=self.random_state
            ),
            "color": "mediumseagreen"
        }
        
        models["AdaBoost"] = {
            "model": AdaBoostRegressor(
                n_estimators=100, learning_rate=0.1, random_state=self.random_state
            ),
            "color": "gold"
        }
        
        models["DecisionTree"] = {
            "model": DecisionTreeRegressor(
                max_depth=None, random_state=self.random_state
            ),
            "color": "orchid"
        }
        
        # Linear models
        models["Ridge"] = {
            "model": Ridge(alpha=1.0, random_state=self.random_state),
            "color": "lightblue"
        }
        
        models["Lasso"] = {
            "model": Lasso(alpha=0.1, random_state=self.random_state),
            "color": "lightcoral"
        }
        
        models["ElasticNet"] = {
            "model": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=self.random_state),
            "color": "lightgreen"
        }
        
        # Support Vector Regression
        models["SVR"] = {
            "model": SVR(kernel='rbf', C=1.0, epsilon=0.1),
            "color": "plum"
        }
        
        # Neural Network
        models["MLP"] = {
            "model": MLPRegressor(
                hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                max_iter=500, random_state=self.random_state
            ),
            "color": "tan"
        }
        
        # k-Nearest Neighbors
        models["KNN"] = {
            "model": KNeighborsRegressor(
                n_neighbors=3, weights="distance"
            ),
            "color": "darkcyan"
        }
        
        # Histogram-based Gradient Boosting
        models["HistGBR"] = {
            "model": HistGradientBoostingRegressor(
                max_depth=6, learning_rate=0.1,
                max_iter=300, random_state=self.random_state
            ),
            "color": "darkslateblue"
        }
        
        # XGBoost (if available)
        if XGBOOST_AVAILABLE:
            models["XGBoost"] = {
                "model": XGBRegressor(
                    n_estimators=300, max_depth=6, learning_rate=0.1,
                    random_state=self.random_state
                ),
                "color": "darkorange"
            }
        
        # LightGBM (if available)
        if LIGHTGBM_AVAILABLE:
            models["LightGBM"] = {
                "model": LGBMRegressor(
                    n_estimators=300, max_depth=6, learning_rate=0.1,
                    random_state=self.random_state, verbose=-1
                ),
                "color": "darkviolet"
            }
        
        # CatBoost (if available)
        if CATBOOST_AVAILABLE:
            models["CatBoost"] = {
                "model": CatBoostRegressor(
                    depth=6, learning_rate=0.1, iterations=300,
                    verbose=False, random_state=self.random_state
                ),
                "color": "darkgreen"
            }
        
        return models
    
    def evaluate_model(self, model, name: str) -> Dict:
        """Evaluate a single model"""
        print(f"\n{'='*70}")
        print(f"Evaluating: {name}")
        print(f"{'='*70}")
        
        # Create pipeline with scaler
        from sklearn.pipeline import Pipeline
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        
        # Training time
        start_time = time.time()
        pipeline.fit(self.X_train, self.y_reg_train)
        train_time = time.time() - start_time
        
        # Cross-validation
        print("  Running 5-fold cross-validation...")
        # Use a clipped MAE scorer so CV is consistent with test-time clipping to [0, 1]
        def _clipped_mae(y_true, y_pred):
            y_pred = np.clip(y_pred, 0.0, 1.0)
            return mean_absolute_error(y_true, y_pred)
        clipped_mae_scorer = make_scorer(_clipped_mae, greater_is_better=False)
        cv_scores = cross_val_score(
            pipeline, self.X_train, self.y_reg_train,
            cv=5, scoring=clipped_mae_scorer, n_jobs=-1
        )
        cv_mae = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Test predictions
        y_reg_pred = np.clip(pipeline.predict(self.X_test), 0.0, 1.0)
        y_cls_pred = np.array([self._crit_to_class(c) for c in y_reg_pred])
        
        # Regression metrics
        mae = mean_absolute_error(self.y_reg_test, y_reg_pred)
        mse = mean_squared_error(self.y_reg_test, y_reg_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.y_reg_test, y_reg_pred)
        
        # Classification metrics
        acc = accuracy_score(self.y_cls_test, y_cls_pred)
        precision = precision_score(self.y_cls_test, y_cls_pred, average='weighted', zero_division=0)
        recall = recall_score(self.y_cls_test, y_cls_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_cls_test, y_cls_pred, average='weighted', zero_division=0)
        
        # Inference time
        start_time = time.time()
        for _ in range(100):
            _ = pipeline.predict(self.X_test[:1])
        inference_time = (time.time() - start_time) / 100
        
        results = {
            "name": name,
            "train_time": train_time,
            "inference_time": inference_time,
            "cv_mae": cv_mae,
            "cv_mae_std": cv_std,
            "test_mae": mae,
            "test_rmse": rmse,
            "test_r2": r2,
            "test_accuracy": acc,
            "test_precision": precision,
            "test_recall": recall,
            "test_f1": f1,
            "y_reg_pred": y_reg_pred,
            "y_cls_pred": y_cls_pred,
            "pipeline": pipeline
        }
        
        print(f"  Training time: {train_time:.3f}s")
        print(f"  CV MAE: {cv_mae:.4f} ± {cv_std:.4f}")
        print(f"  Test Accuracy: {acc:.4f}")
        print(f"  Test R²: {r2:.4f}")
        print(f"  Test MAE: {mae:.4f}")
        print(f"  Inference time: {inference_time*1000:.2f}ms")
        
        return results
    
    def compare_all_models(self, output_dir: str = "model_comparison"):
        """Compare all models systematically"""
        os.makedirs(output_dir, exist_ok=True)
        
        models = self._get_all_models()
        results_list = []
        
        print("\n" + "="*70)
        print("SYSTEMATIC MODEL COMPARISON")
        print("="*70)
        print(f"\nTesting {len(models)} models...")
        
        # Evaluate each model
        for name, model_info in models.items():
            try:
                results = self.evaluate_model(model_info["model"], name)
                results["color"] = model_info["color"]
                results_list.append(results)
            except Exception as e:
                print(f"  ERROR: {name} failed - {e}")
                continue
        
        # Create comparison DataFrame
        df_results = pd.DataFrame([
            {
                "Model": r["name"],
                "CV_MAE": r["cv_mae"],
                "CV_MAE_Std": r["cv_mae_std"],
                "Test_Accuracy": r["test_accuracy"],
                "Test_R2": r["test_r2"],
                "Test_MAE": r["test_mae"],
                "Test_RMSE": r["test_rmse"],
                "Test_Precision": r["test_precision"],
                "Test_Recall": r["test_recall"],
                "Test_F1": r["test_f1"],
                "Train_Time_s": r["train_time"],
                "Inference_Time_ms": r["inference_time"] * 1000
            }
            for r in results_list
        ])
        
        # Compute weighted score (same as in _identify_best_model)
        if len(df_results) > 0:
            # Avoid divide-by-zero by adding tiny eps where needed
            eps = 1e-12
            acc_min, acc_max = df_results["Test_Accuracy"].min(), df_results["Test_Accuracy"].max()
            r2_min, r2_max = df_results["Test_R2"].min(), df_results["Test_R2"].max()
            mae_min, mae_max = df_results["Test_MAE"].min(), df_results["Test_MAE"].max()
            t_min, t_max = df_results["Inference_Time_ms"].min(), df_results["Inference_Time_ms"].max()

            norm_accuracy = (df_results["Test_Accuracy"] - acc_min) / max(acc_max - acc_min, eps)
            norm_r2 = (df_results["Test_R2"] - r2_min) / max(r2_max - r2_min, eps)
            norm_mae = 1 - (df_results["Test_MAE"] - mae_min) / max(mae_max - mae_min, eps)
            norm_speed = 1 - (df_results["Inference_Time_ms"] - t_min) / max(t_max - t_min, eps)

            weights = {"accuracy": 0.4, "r2": 0.3, "mae": 0.2, "speed": 0.1}
            df_results["Weighted_Score"] = (
                weights["accuracy"] * norm_accuracy +
                weights["r2"] * norm_r2 +
                weights["mae"] * norm_mae +
                weights["speed"] * norm_speed
            )
        
        # Sort by accuracy (or R²)
        df_results = df_results.sort_values("Test_Accuracy", ascending=False)
        
        # Save results
        df_results.to_csv(f"{output_dir}/model_comparison_results.csv", index=False)
        print(f"\nSaved results to {output_dir}/model_comparison_results.csv")
        
        # Create a dedicated Weighted Score table image
        try:
            self._create_weighted_score_table_plot(df_results, output_dir)
        except Exception as e:
            print(f"Warning: failed to create weighted score table plot: {e}")
        
        # Create visualizations
        self._create_comparison_plots(results_list, output_dir)
        
        # Identify best model
        best_model = self._identify_best_model(results_list, df_results)
        
        # Save summary
        summary = {
            "best_model": best_model["name"],
            "best_accuracy": best_model["accuracy"],
            "best_r2": best_model["r2"],
            "best_mae": best_model["mae"],
            "total_models_tested": len(results_list),
            "comparison_date": pd.Timestamp.now().isoformat()
        }
        
        with open(f"{output_dir}/best_model_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nSaved summary to {output_dir}/best_model_summary.json")
        
        return results_list, df_results, best_model
    
    def _identify_best_model(self, results_list: List[Dict], df_results: pd.DataFrame) -> Dict:
        """Identify the best model based on multiple criteria"""
        
        # Weighted scoring (you can adjust weights)
        weights = {
            "accuracy": 0.4,
            "r2": 0.3,
            "mae": 0.2,
            "speed": 0.1
        }
        
        # Normalize scores
        df_norm = df_results.copy()
        df_norm["norm_accuracy"] = (df_norm["Test_Accuracy"] - df_norm["Test_Accuracy"].min()) / (df_norm["Test_Accuracy"].max() - df_norm["Test_Accuracy"].min())
        df_norm["norm_r2"] = (df_norm["Test_R2"] - df_norm["Test_R2"].min()) / (df_norm["Test_R2"].max() - df_norm["Test_R2"].min())
        df_norm["norm_mae"] = 1 - (df_norm["Test_MAE"] - df_norm["Test_MAE"].min()) / (df_norm["Test_MAE"].max() - df_norm["Test_MAE"].min())
        df_norm["norm_speed"] = 1 - (df_norm["Inference_Time_ms"] - df_norm["Inference_Time_ms"].min()) / (df_norm["Inference_Time_ms"].max() - df_norm["Inference_Time_ms"].min())
        
        # Weighted score
        df_norm["weighted_score"] = (
            weights["accuracy"] * df_norm["norm_accuracy"] +
            weights["r2"] * df_norm["norm_r2"] +
            weights["mae"] * df_norm["norm_mae"] +
            weights["speed"] * df_norm["norm_speed"]
        )
        
        # NOTE:
        # - df_results may have a non‑contiguous index (e.g. after sorting)
        # - idxmax() returns the *index label*, not the positional index
        #   so we MUST use .loc, not .iloc, to avoid picking the wrong row.
        best_idx = df_norm["weighted_score"].idxmax()
        best_row = df_results.loc[best_idx]
        
        best_result = next(r for r in results_list if r["name"] == best_row["Model"])
        
        print("\n" + "="*70)
        print("BEST MODEL IDENTIFIED")
        print("="*70)
        print(f"\nModel: {best_row['Model']}")
        print(f"  Accuracy: {best_row['Test_Accuracy']:.4f}")
        print(f"  R² Score: {best_row['Test_R2']:.4f}")
        print(f"  MAE: {best_row['Test_MAE']:.4f}")
        print(f"  RMSE: {best_row['Test_RMSE']:.4f}")
        print(f"  F1-Score: {best_row['Test_F1']:.4f}")
        print(f"  Training Time: {best_row['Train_Time_s']:.3f}s")
        print(f"  Inference Time: {best_row['Inference_Time_ms']:.2f}ms")
        print(f"  Weighted Score: {df_norm.loc[best_idx, 'weighted_score']:.4f}")
        
        return {
            "name": best_row["Model"],
            "accuracy": float(best_row["Test_Accuracy"]),
            "r2": float(best_row["Test_R2"]),
            "mae": float(best_row["Test_MAE"]),
            "result": best_result
        }
    
    def _create_comparison_plots(self, results_list: List[Dict], output_dir: str):
        """Create comprehensive comparison visualizations"""
        
        df_results = pd.DataFrame([
            {
                "Model": r["name"],
                "Accuracy": r["test_accuracy"],
                "R2": r["test_r2"],
                "MAE": r["test_mae"],
                "RMSE": r["test_rmse"],
                "F1": r["test_f1"],
                "Train_Time": r["train_time"],
                "Inference_Time": r["inference_time"] * 1000,
                "Color": r["color"]
            }
            for r in results_list
        ])
        
        # Sort by accuracy
        df_results = df_results.sort_values("Accuracy", ascending=False)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Accuracy comparison
        ax1 = fig.add_subplot(gs[0, 0])
        bars = ax1.barh(df_results["Model"], df_results["Accuracy"], color=df_results["Color"])
        ax1.set_xlabel("Accuracy", fontweight='bold')
        ax1.set_title("Classification Accuracy Comparison", fontweight='bold', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Accuracy"])):
            ax1.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax1.invert_yaxis()
        
        # 2. R² comparison
        ax2 = fig.add_subplot(gs[0, 1])
        bars = ax2.barh(df_results["Model"], df_results["R2"], color=df_results["Color"])
        ax2.set_xlabel("R² Score", fontweight='bold')
        ax2.set_title("Regression R² Score Comparison", fontweight='bold', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["R2"])):
            ax2.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax2.invert_yaxis()
        
        # 3. MAE comparison
        ax3 = fig.add_subplot(gs[0, 2])
        bars = ax3.barh(df_results["Model"], df_results["MAE"], color=df_results["Color"])
        ax3.set_xlabel("MAE", fontweight='bold')
        ax3.set_title("Mean Absolute Error Comparison", fontweight='bold', fontsize=12)
        ax3.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["MAE"])):
            ax3.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax3.invert_yaxis()
        
        # 4. Speed comparison (inference time)
        ax4 = fig.add_subplot(gs[1, 0])
        bars = ax4.barh(df_results["Model"], df_results["Inference_Time"], color=df_results["Color"])
        ax4.set_xlabel("Inference Time (ms)", fontweight='bold')
        ax4.set_title("Inference Speed Comparison", fontweight='bold', fontsize=12)
        ax4.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Inference_Time"])):
            ax4.text(val, i, f' {val:.2f}ms', va='center', fontsize=9)
        ax4.invert_yaxis()
        
        # 5. Training time comparison
        ax5 = fig.add_subplot(gs[1, 1])
        bars = ax5.barh(df_results["Model"], df_results["Train_Time"], color=df_results["Color"])
        ax5.set_xlabel("Training Time (s)", fontweight='bold')
        ax5.set_title("Training Speed Comparison", fontweight='bold', fontsize=12)
        ax5.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Train_Time"])):
            ax5.text(val, i, f' {val:.2f}s', va='center', fontsize=9)
        ax5.invert_yaxis()
        
        # 6. F1-Score comparison
        ax6 = fig.add_subplot(gs[1, 2])
        bars = ax6.barh(df_results["Model"], df_results["F1"], color=df_results["Color"])
        ax6.set_xlabel("F1-Score", fontweight='bold')
        ax6.set_title("F1-Score Comparison", fontweight='bold', fontsize=12)
        ax6.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["F1"])):
            ax6.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax6.invert_yaxis()
        
        # 7. Accuracy vs R² scatter
        ax7 = fig.add_subplot(gs[2, 0])
        scatter = ax7.scatter(df_results["R2"], df_results["Accuracy"], 
                             s=200, c=df_results["Color"], alpha=0.7, edgecolors='black')
        for i, row in df_results.iterrows():
            ax7.annotate(row["Model"], (row["R2"], row["Accuracy"]), 
                        fontsize=8, ha='center', va='bottom')
        ax7.set_xlabel("R² Score", fontweight='bold')
        ax7.set_ylabel("Accuracy", fontweight='bold')
        ax7.set_title("Accuracy vs R² Score", fontweight='bold', fontsize=12)
        ax7.grid(True, linestyle='--', alpha=0.3)
        
        # 8. MAE vs Inference Time
        ax8 = fig.add_subplot(gs[2, 1])
        scatter = ax8.scatter(df_results["Inference_Time"], df_results["MAE"],
                             s=200, c=df_results["Color"], alpha=0.7, edgecolors='black')
        for i, row in df_results.iterrows():
            ax8.annotate(row["Model"], (row["Inference_Time"], row["MAE"]),
                        fontsize=8, ha='center', va='bottom')
        ax8.set_xlabel("Inference Time (ms)", fontweight='bold')
        ax8.set_ylabel("MAE", fontweight='bold')
        ax8.set_title("MAE vs Inference Speed", fontweight='bold', fontsize=12)
        ax8.grid(True, linestyle='--', alpha=0.3)
        
        # 9. Comprehensive metrics table
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.axis('off')
        
        # Create table
        table_data = df_results[["Model", "Accuracy", "R2", "MAE", "F1"]].head(10)
        table_data = table_data.round(4)
        table = ax9.table(cellText=table_data.values,
                         colLabels=table_data.columns,
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        ax9.set_title("Top 10 Models Summary", fontweight='bold', fontsize=12, pad=20)
        
        plt.suptitle("Comprehensive Model Comparison", fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(f"{output_dir}/model_comparison_comprehensive.png", dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {output_dir}/model_comparison_comprehensive.png")
        plt.close()
        
        # Create detailed metrics plot
        self._create_detailed_metrics_plot(results_list, output_dir)
        
        # Also create split images (4 panels and 5 panels)
        try:
            self._create_split_comparison_plots(results_list, output_dir)
        except Exception as e:
            print(f"Warning: failed to create split comparison plots: {e}")
    
    def _create_detailed_metrics_plot(self, results_list: List[Dict], output_dir: str):
        """Create detailed metrics comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Detailed Model Performance Metrics", fontsize=16, fontweight='bold')
        
        df_results = pd.DataFrame([
            {
                "Model": r["name"],
                "Accuracy": r["test_accuracy"],
                "R2": r["test_r2"],
                "MAE": r["test_mae"],
                "RMSE": r["test_rmse"],
                "Precision": r["test_precision"],
                "Recall": r["test_recall"],
                "F1": r["test_f1"],
                "CV_MAE": r["cv_mae"],
                "Inference_Time": r["inference_time"] * 1000,  # ms
                "Train_Time": r["train_time"],
                "Color": r["color"]
            }
            for r in results_list
        ]).sort_values("Accuracy", ascending=False)
        
        # 1. All regression metrics
        ax = axes[0, 0]
        x = np.arange(len(df_results))
        width = 0.25
        ax.bar(x - width, df_results["R2"], width, label='R²', alpha=0.8)
        ax.bar(x, 1 - df_results["MAE"], width, label='1-MAE (normalized)', alpha=0.8)
        ax.bar(x + width, 1 - df_results["RMSE"], width, label='1-RMSE (normalized)', alpha=0.8)
        ax.set_xlabel("Model", fontweight='bold')
        ax.set_ylabel("Score", fontweight='bold')
        ax.set_title("Regression Metrics Comparison", fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_results["Model"], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3, axis='y')
        
        # 2. All classification metrics
        ax = axes[0, 1]
        x = np.arange(len(df_results))
        width = 0.25
        ax.bar(x - width, df_results["Accuracy"], width, label='Accuracy', alpha=0.8)
        ax.bar(x, df_results["Precision"], width, label='Precision', alpha=0.8)
        ax.bar(x + width, df_results["Recall"], width, label='Recall', alpha=0.8)
        ax.set_xlabel("Model", fontweight='bold')
        ax.set_ylabel("Score", fontweight='bold')
        ax.set_title("Classification Metrics Comparison", fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_results["Model"], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3, axis='y')
        
        # 3. CV MAE comparison
        ax = axes[1, 0]
        # Replace CV MAE panel with Training Speed comparison
        bars = ax.barh(df_results["Model"], df_results["Train_Time"], color=df_results["Color"])
        ax.set_xlabel("Training Time (s)", fontweight='bold')
        ax.set_title("Training Speed Comparison", fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Train_Time"])):
            ax.text(val, i, f' {val:.2f}s', va='center', fontsize=9)
        ax.invert_yaxis()
        
        # 4. Inference speed comparison (lower is better)
        ax = axes[1, 1]
        bars = ax.barh(df_results["Model"], df_results["Inference_Time"], color=df_results["Color"])
        ax.set_xlabel("Inference Time (ms)", fontweight='bold')
        ax.set_title("Inference Speed Comparison (Lower is Better)", fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Inference_Time"])):
            ax.text(val, i, f' {val:.2f}ms', va='center', fontsize=9)
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_comparison_detailed.png", dpi=300, bbox_inches='tight')
        print(f"Saved detailed metrics to {output_dir}/model_comparison_detailed.png")
        plt.close()


    def _create_split_comparison_plots(self, results_list: List[Dict], output_dir: str):
        """Create two standalone images: first 4 panels and remaining 5 panels."""
        df_results = pd.DataFrame([
            {
                "Model": r["name"],
                "Accuracy": r["test_accuracy"],
                "R2": r["test_r2"],
                "MAE": r["test_mae"],
                "RMSE": r["test_rmse"],
                "F1": r["test_f1"],
                "Train_Time": r["train_time"],
                "Inference_Time": r["inference_time"] * 1000,
                "Color": r["color"]
            }
            for r in results_list
        ]).sort_values("Accuracy", ascending=False)
        
        # Part 1: 4 panels (Accuracy, R2, MAE, Inference Time)
        fig1 = plt.figure(figsize=(16, 10))
        gs1 = fig1.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Accuracy
        ax = fig1.add_subplot(gs1[0, 0])
        bars = ax.barh(df_results["Model"], df_results["Accuracy"], color=df_results["Color"])
        ax.set_xlabel("Accuracy", fontweight='bold')
        ax.set_title("Classification Accuracy Comparison", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Accuracy"])):
            ax.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax.invert_yaxis()
        
        # R2
        ax = fig1.add_subplot(gs1[0, 1])
        bars = ax.barh(df_results["Model"], df_results["R2"], color=df_results["Color"])
        ax.set_xlabel("R² Score", fontweight='bold')
        ax.set_title("Regression R² Score Comparison", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["R2"])):
            ax.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax.invert_yaxis()
        
        # MAE
        ax = fig1.add_subplot(gs1[1, 0])
        bars = ax.barh(df_results["Model"], df_results["MAE"], color=df_results["Color"])
        ax.set_xlabel("MAE", fontweight='bold')
        ax.set_title("Mean Absolute Error Comparison", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["MAE"])):
            ax.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax.invert_yaxis()
        
        # Inference Time
        ax = fig1.add_subplot(gs1[1, 1])
        bars = ax.barh(df_results["Model"], df_results["Inference_Time"], color=df_results["Color"])
        ax.set_xlabel("Inference Time (ms)", fontweight='bold')
        ax.set_title("Inference Speed Comparison", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["Inference_Time"])):
            ax.text(val, i, f' {val:.2f}ms', va='center', fontsize=9)
        ax.invert_yaxis()
        
        plt.suptitle("Comprehensive Model Comparison (Panels 1–4)", fontsize=16, fontweight='bold', y=0.995)
        out1 = f"{output_dir}/model_comparison_comprehensive_4panels.png"
        plt.savefig(out1, dpi=300, bbox_inches='tight')
        print(f"Saved split (4 panels) comparison to {out1}")
        plt.close(fig1)
        
        # Part 2: 5 panels (Training Time, F1, two scatters, table)
        # Note: remove Training Speed panel per request
        fig2 = plt.figure(figsize=(16, 12))
        gs2 = fig2.add_gridspec(2, 2, hspace=0.35, wspace=0.35)
        
        # F1
        ax = fig2.add_subplot(gs2[0, 0])
        bars = ax.barh(df_results["Model"], df_results["F1"], color=df_results["Color"])
        ax.set_xlabel("F1-Score", fontweight='bold')
        ax.set_title("F1-Score Comparison", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        for i, (bar, val) in enumerate(zip(bars, df_results["F1"])):
            ax.text(val, i, f' {val:.4f}', va='center', fontsize=9)
        ax.invert_yaxis()
        
        # Accuracy vs R2 scatter
        ax = fig2.add_subplot(gs2[0, 1])
        _ = ax.scatter(df_results["R2"], df_results["Accuracy"], s=200, c=df_results["Color"], alpha=0.7, edgecolors='black')
        for i, row in df_results.iterrows():
            ax.annotate(row["Model"], (row["R2"], row["Accuracy"]), fontsize=8, ha='center', va='bottom')
        ax.set_xlabel("R² Score", fontweight='bold')
        ax.set_ylabel("Accuracy", fontweight='bold')
        ax.set_title("Accuracy vs R² Score", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # MAE vs Inference Time scatter
        ax = fig2.add_subplot(gs2[1, 0])
        _ = ax.scatter(df_results["Inference_Time"], df_results["MAE"], s=200, c=df_results["Color"], alpha=0.7, edgecolors='black')
        for i, row in df_results.iterrows():
            ax.annotate(row["Model"], (row["Inference_Time"], row["MAE"]), fontsize=8, ha='center', va='bottom')
        ax.set_xlabel("Inference Time (ms)", fontweight='bold')
        ax.set_ylabel("MAE", fontweight='bold')
        ax.set_title("MAE vs Inference Speed", fontweight='bold', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # Table
        ax = fig2.add_subplot(gs2[1, 1])
        ax.axis('off')
        table_data = df_results[["Model", "Accuracy", "R2", "MAE", "F1"]].head(10).round(4)
        table = ax.table(cellText=table_data.values, colLabels=table_data.columns, cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        ax.set_title("Top 10 Models Summary", fontweight='bold', fontsize=12, pad=10)
        
        plt.suptitle("Comprehensive Model Comparison (Panels 5–9)", fontsize=16, fontweight='bold', y=0.995)
        out2 = f"{output_dir}/model_comparison_comprehensive_5panels.png"
        plt.savefig(out2, dpi=300, bbox_inches='tight')
        print(f"Saved split (5 panels) comparison to {out2}")
        plt.close(fig2)

    def _create_weighted_score_table_plot(self, df_results: pd.DataFrame, output_dir: str):
        """Create a standalone image containing a table sorted by Weighted_Score."""
        if "Weighted_Score" not in df_results.columns:
            return  # nothing to render
        
        df_sorted = df_results.sort_values("Weighted_Score", ascending=False).copy()
        # Select concise columns for presentation
        cols = ["Model", "Test_Accuracy", "Test_R2", "Test_MAE", "Inference_Time_ms", "Weighted_Score"]
        present = [c for c in cols if c in df_sorted.columns]
        table_df = df_sorted[present].round({
            "Test_Accuracy": 4, "Test_R2": 4, "Test_MAE": 4, "Inference_Time_ms": 2, "Weighted_Score": 4
        })
        
        # Limit rows to keep image readable
        table_df = table_df.head(12)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis("off")
        table = ax.table(
            cellText=table_df.values,
            colLabels=table_df.columns,
            loc="center",
            cellLoc="center",
            colLoc="center",
            bbox=[0, 0, 1, 1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.6)
        ax.set_title("Models Ranked by Weighted Score", fontweight="bold", fontsize=14, pad=10)
        plt.tight_layout()
        out_path = f"{output_dir}/model_comparison_weighted_table.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved weighted score table to {out_path}")
        plt.close()

def main():
    import argparse
    
    ap = argparse.ArgumentParser(description="Systematic Model Comparison Framework")
    ap.add_argument("--csv", type=str, default="dataset/labels_user_fixed.csv",
                    help="Path to labels CSV")
    ap.add_argument("--roots", type=str, nargs="*", default=["Lowload", "HighLoad"],
                    help="Directories to search for images")
    ap.add_argument("--output_dir", type=str, default="model_comparison",
                    help="Output directory for results")
    ap.add_argument("--low_threshold", type=float, default=0.33,
                    help="Low/Medium threshold")
    ap.add_argument("--medium_threshold", type=float, default=0.67,
                    help="Medium/High threshold")
    
    args = ap.parse_args()
    
    # Create comparator
    comparator = ModelComparator(
        csv_path=args.csv,
        search_roots=args.roots,
        low_threshold=args.low_threshold,
        medium_threshold=args.medium_threshold
    )
    
    # Run comparison
    results_list, df_results, best_model = comparator.compare_all_models(args.output_dir)
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE!")
    print("="*70)
    print(f"\nResults saved to: {args.output_dir}/")
    print(f"  - model_comparison_results.csv")
    print(f"  - model_comparison_comprehensive.png")
    print(f"  - model_comparison_detailed.png")
    print(f"  - best_model_summary.json")
    print(f"\nBest Model: {best_model['name']}")
    print(f"  Accuracy: {best_model['accuracy']:.4f}")
    print(f"  R²: {best_model['r2']:.4f}")
    print(f"  MAE: {best_model['mae']:.4f}")


if __name__ == "__main__":
    main()

