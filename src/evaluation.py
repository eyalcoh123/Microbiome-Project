"""
Evaluation module for microbiome prediction models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from scipy.spatial.distance import braycurtis, cosine, euclidean
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold, KFold
from src.preprocessing import DataPreprocessor
from src.models.general_model import GeneralModel
from src.models.seasonal_model import SeasonalModel
from src.models.timeseries_model import TimeSeriesModel


class ModelEvaluator:
    """Class for evaluating microbiome prediction models"""
    
    def __init__(self):
        """Initialize evaluator"""
        self.metrics = {}
    
    def calculate_bray_curtis_distance(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Bray-Curtis distance between true and predicted compositions"""
        distances = []
        for i in range(len(y_true)):
            dist = float(braycurtis(y_true[i], y_pred[i]))
            distances.append(dist)
        return float(np.mean(distances))
        for i in range(len(y_true)):
            sim = 1 - cosine(y_true[i], y_pred[i])  # Convert distance to similarity
            similarities.append(sim)
        return np.mean(similarities)
    
    def calculate_euclidean_distance(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Euclidean distance between true and predicted compositions"""
        distances = []
        for i in range(len(y_true)):
            dist = float(euclidean(y_true[i], y_pred[i]))
            distances.append(dist)
        return float(np.mean(distances))
        # Count predictions within threshold of true values
        within_threshold = np.abs(y_true - y_pred) <= threshold
        accuracy = np.mean(within_threshold)
        return accuracy
    
    def evaluate_predictions(self, y_true: np.ndarray, y_pred: np.ndarray, 
                           model_name: str = "Model") -> Dict[str, float]:
        """Evaluate predictions using multiple metrics"""
        
        # Ensure inputs are numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calculate metrics
        metrics = {
            'bray_curtis_distance': self.calculate_bray_curtis_distance(y_true, y_pred),
            'cosine_similarity': float(np.mean([1 - cosine(y_true[i], y_pred[i]) for i in range(len(y_true))])),
            'euclidean_distance': self.calculate_euclidean_distance(y_true, y_pred),
            'compositional_accuracy_0.1': float(np.mean(np.abs(y_true - y_pred) <= 0.1)),
            'compositional_accuracy_0.05': float(np.mean(np.abs(y_true - y_pred) <= 0.05)),
            'mse': mean_squared_error(y_true, y_pred),
            'mae': mean_absolute_error(y_true, y_pred)
        }
        
        # Store metrics
        self.metrics[model_name] = metrics
        
        # Print results
        print(f"\n=== Evaluation Results for {model_name} ===")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return metrics
    
    def compare_models(self, model_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """Compare multiple models"""
        comparison_df = pd.DataFrame(model_results).T
        return comparison_df
    
    def plot_prediction_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                 model_name: str = "Model", 
                                 n_families: int = 10) -> None:
        """Plot predicted vs actual values for top microbiome families"""
        
        # Get top families by mean abundance
        mean_abundance = np.mean(y_true, axis=0)
        top_indices = np.argsort(mean_abundance)[-n_families:]
        
        # Create subplots
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        for i, idx in enumerate(top_indices):
            ax = axes[i]
            ax.scatter(y_true[:, idx], y_pred[:, idx], alpha=0.6)
            ax.plot([0, 1], [0, 1], 'r--', alpha=0.8)  # Perfect prediction line
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(f'Family {idx}')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'Predicted vs Actual - {model_name}', fontsize=16)
        plt.tight_layout()
        plt.show()

    def plot_composition_comparison(self, y_true: np.ndarray, y_pred: np.ndarray,
                                    sample_indices=None,
                                    model_name: str = "Model") -> None:
        """Plot composition comparison for specific samples"""

        if sample_indices is None:
            np.random.seed(42)  # Ensure reproducibility
        sample_indices = np.random.choice(len(y_true), min(5, len(y_true)), replace=False)
        
        fig, axes = plt.subplots(len(sample_indices), 1, figsize=(15, 3*len(sample_indices)))
        if len(sample_indices) == 1:
            axes = [axes]
        
        for i, idx in enumerate(sample_indices):
            ax = axes[i]
            
            # Get top families for this sample
            top_families = np.argsort(y_true[idx])[-10:]  # Top 10 families
            
            x = np.arange(len(top_families))
            width = 0.35
            
            ax.bar(x - width/2, y_true[idx][top_families], width, label='Actual', alpha=0.8)
            ax.bar(x + width/2, y_pred[idx][top_families], width, label='Predicted', alpha=0.8)
            
            ax.set_xlabel('Microbiome Family')
            ax.set_ylabel('Abundance')
            ax.set_title(f'Sample {idx} - {model_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_metrics_comparison(self, model_results: Dict[str, Dict[str, float]]) -> None:
        """Plot comparison of metrics across models"""
        
        comparison_df = self.compare_models(model_results)
        
        # Select key metrics for visualization
        key_metrics = ['bray_curtis_distance', 'cosine_similarity', 'euclidean_distance']
        
        fig, axes = plt.subplots(1, len(key_metrics), figsize=(15, 5))
        if len(key_metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(key_metrics):
            ax = axes[i]
            comparison_df[metric].plot(kind='bar', ax=ax)
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_ylabel('Score')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Model Performance Comparison', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def generate_evaluation_report(self, model_results: Dict[str, Dict[str, float]]) -> str:
        """Generate a comprehensive evaluation report"""
        
        report = "=== MICROBIOME PREDICTION MODEL EVALUATION REPORT ===\n\n"
        
        # Overall comparison
        comparison_df = self.compare_models(model_results)
        report += "Overall Model Performance:\n"
        report += comparison_df.to_string()
        report += "\n\n"
        
        # Best model for each metric
        report += "Best Model for Each Metric:\n"
        for metric in comparison_df.columns:
            if 'distance' in metric.lower():
                best_model = comparison_df[metric].idxmin()
                best_value = comparison_df[metric].min()
            else:
                best_model = comparison_df[metric].idxmax()
                best_value = comparison_df[metric].max()
            
            report += f"{metric}: {best_model} ({best_value:.4f})\n"
        
        return report 

    def cross_validate_general(self,
                               data_loader,
                               config: Dict[str, Any],
                               n_splits: int = 5,
                               group_by: str = 'baboon_id') -> Dict[str, float]:
        """
        Perform group-wise K-fold cross validation for the General model.
        - group_by: 'baboon_id' (default) or 'social_group'
        Ensures each baboon (or group) appears only in one fold.
        Returns average metrics across folds.
        """
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data

        X, y = data_loader.prepare_features_targets()
        groups = combined.loc[X.index, group_by]

        gkf = GroupKFold(n_splits=n_splits)
        fold_metrics: List[Dict[str, float]] = []

        for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
            print(f"\n[CV-General] Fold {fold_num}/{n_splits} - group_by={group_by}")
            X_train_raw = X.iloc[train_idx].copy(); y_train = y.iloc[train_idx].copy()
            X_test_raw = X.iloc[test_idx].copy(); y_test = y.iloc[test_idx].copy()

            preproc = DataPreprocessor()
            X_train_dt = preproc.transform_datetime_features(X_train_raw, fit=True)
            X_train_enc = preproc.encode_categorical_features(X_train_dt)
            X_train_scaled = preproc.scale_features(X_train_enc, fit=True)

            X_test_dt = preproc.transform_datetime_features(X_test_raw, fit=False)
            X_test_enc = preproc.encode_categorical_features(X_test_dt)
            X_test_scaled = preproc.scale_features(X_test_enc, fit=False)

            model = GeneralModel(config)
            model.train(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            metrics = self.evaluate_predictions(y_test.values, y_pred, model_name=f"General Fold {fold_num}")
            fold_metrics.append(metrics)

        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
        print("\n=== Cross-Validation (General Model) Average Metrics ===")
        for k, v in avg_metrics.items():
            print(f"{k}: {v:.4f}")
        self.metrics['General Model (CV Avg)'] = avg_metrics
        return avg_metrics

    def cross_validate_seasonal(
                                self,
                                data_loader,
                                config: Dict[str, Any],
                                n_splits: int = 4,
                                group_by: str = 'baboon_id') -> Dict[str, float]:
        """
        Per-season GroupKFold CV with K=4. Groups are baboons by default (fallback to social_group if missing).
        """
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data

        # Fallback logic for grouping
        if group_by not in combined.columns:
            group_by = 'social_group'

        seasons = combined['season'].unique()
        fold_metrics: List[Dict[str, float]] = []

        for season in seasons:
            print(f"\n[CV-Seasonal] Season={season} - GroupKFold K={n_splits} group_by={group_by}")
            season_mask = combined['season'] == season
            X_all, y_all = data_loader.prepare_features_targets()
            X_season = X_all.loc[season_mask].copy()
            y_season = y_all.loc[season_mask].copy()
            groups = combined.loc[X_season.index, group_by]

            gkf = GroupKFold(n_splits=n_splits)
            for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X_season, y_season, groups=groups), start=1):
                print(f"  Fold {fold_num}/{n_splits}")
                X_train_raw = X_season.iloc[train_idx].copy(); y_train = y_season.iloc[train_idx].copy()
                X_test_raw = X_season.iloc[test_idx].copy(); y_test = y_season.iloc[test_idx].copy()

                preproc = DataPreprocessor()
                X_train_dt = preproc.transform_datetime_features(X_train_raw, fit=True)
                X_train_enc = preproc.encode_categorical_features(X_train_dt)
                X_train_scaled = preproc.scale_features(X_train_enc, fit=True)

                X_test_dt = preproc.transform_datetime_features(X_test_raw, fit=False)
                X_test_enc = preproc.encode_categorical_features(X_test_dt)
                X_test_scaled = preproc.scale_features(X_test_enc, fit=False)

                model = SeasonalModel(config)
                model.train(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)

                metrics = self.evaluate_predictions(y_test.values, y_pred, model_name=f"Seasonal {season} Fold {fold_num}")
                fold_metrics.append(metrics)

        # Aggregate across all season folds
        if not fold_metrics:
            return {}
        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
        print("\n=== Cross-Validation (Seasonal Model) Average Metrics Across Seasons ===")
        for k, v in avg_metrics.items():
            print(f"{k}: {v:.4f}")
        self.metrics['Seasonal Model (CV Avg)'] = avg_metrics
        return avg_metrics

    def cross_validate_timeseries(
                                  self,
                                  data_loader,
                                  config: Dict[str, Any],
                                  n_folds: int = 3) -> Dict[str, float]:
        """
        Anchored expanding-window CV (3 folds) synchronized by global cut dates.
        Entity key: baboon_id (fallback to social_group). Requires enough history per sequence.
        """
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data.copy()
        combined['collection_date'] = pd.to_datetime(combined['collection_date'])

        # Keys
        entity_key = 'baboon_id' if 'baboon_id' in combined.columns else 'social_group'
        sequence_length = config['models']['timeseries']['params']['sequence_length']
        min_history = sequence_length + 1

        # Global cut dates T1 < T2 < T3 (quartiles by date)
        dates_sorted = combined['collection_date'].sort_values()
        T1 = dates_sorted.quantile(0.25)
        T2 = dates_sorted.quantile(0.50)
        T3 = dates_sorted.quantile(0.75)
        cuts = [T1, T2, T3]

        # Prepare baboon-wise dataframes
        entities = {eid: df.sort_values('collection_date').copy() for eid, df in combined.groupby(entity_key)}

        # Helper: build sequences for a dict of entity dfs, with target date filter
        def build_sequences(entities_dict, preproc: DataPreprocessor, fit_preproc: bool, date_upper: pd.Timestamp,
                            target_in_range: Tuple[pd.Timestamp, pd.Timestamp] | None):
            metadata_features = data_loader.get_metadata_features()
            microbiome_cols = data_loader.get_microbiome_columns()
            X_list = []; y_list = []

            # Fit scaler/encoders on all train features if requested
            if fit_preproc:
                all_feats = []
                for df in entities_dict.values():
                    df2 = df[df['collection_date'] <= date_upper]
                    if len(df2) >= min_history:
                        all_feats.append(df2[metadata_features])
                if all_feats:
                    feats_concat = pd.concat(all_feats, ignore_index=True)
                    feats_dt = preproc.transform_datetime_features(feats_concat, fit=True)
                    _ = preproc.encode_categorical_features(feats_dt)  # fit encoders
                    _ = preproc.scale_features(_, fit=True)  # fit scaler
            
            for eid, df in entities_dict.items():
                df = df[df['collection_date'] <= date_upper]
                if len(df) < min_history:
                    continue
                df = df.sort_values('collection_date')
                # Feature prep for this entity
                feats_raw = df[metadata_features].copy()
                feats_dt = preproc.transform_datetime_features(feats_raw, fit=False)
                feats_enc = preproc.encode_categorical_features(feats_dt)
                feats_scaled = preproc.scale_features(feats_enc, fit=False)
                # Targets
                Y = data_loader.train_data.set_index('sample')[microbiome_cols]
                # Build sequences
                for i in range(len(df) - sequence_length):
                    target_row = df.iloc[i + sequence_length]
                    target_date = target_row['collection_date']
                    if target_in_range is not None:
                        lo, hi = target_in_range
                        if not (target_date > lo and target_date <= hi):
                            continue
                    X_seq = feats_scaled.iloc[i:i+sequence_length].values
                    y_vec = Y.loc[target_row['sample']].values
                    # normalize target composition
                    y_vec = np.maximum(y_vec, 0); y_vec = y_vec / (y_vec.sum() + 1e-12)
                    X_list.append(X_seq); y_list.append(y_vec)
            if not X_list:
                return None, None
            return np.array(X_list), np.array(y_list)

        fold_metrics: List[Dict[str, float]] = []
        for k in range(n_folds):
            train_end = cuts[k]
            val_end = cuts[k+1] if k+1 < len(cuts) else None
            if val_end is None:
                break
            print(f"\n[CV-TimeSeries] Fold {k+1}/{n_folds}: train_end<= {train_end.date()} | val in ({train_end.date()}, {val_end.date()}]")
            preproc = DataPreprocessor()
            # Build train sequences up to train_end (fit preproc)
            X_train, y_train = build_sequences(entities, preproc, True, train_end, None)
            # Build validation sequences in (train_end, val_end]
            X_val, y_val = build_sequences(entities, preproc, False, val_end, (train_end, val_end))
            if X_train is None or X_val is None:
                print("  Skipping fold (insufficient sequences)")
                continue
            ts_model = TimeSeriesModel(config)
            ts_model.train(X_train, y_train, X_val, y_val)
            y_pred = ts_model.predict(X_val)
            metrics = self.evaluate_predictions(y_val, y_pred, model_name=f"TimeSeries Fold {k+1}")
            fold_metrics.append(metrics)

        if not fold_metrics:
            return {}
        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
        print("\n=== Cross-Validation (Time Series Model) Average Metrics ===")
        for k, v in avg_metrics.items():
            print(f"{k}: {v:.4f}")
        self.metrics['Time Series Model (CV Avg)'] = avg_metrics
        return avg_metrics 

    def grid_search_general(self,
                            data_loader,
                            base_config: Dict[str, Any],
                            param_list: List[Dict[str, Any]],
                            n_splits: int = 5,
                            group_by: str = 'baboon_id') -> pd.DataFrame:
        """
        Grid search over provided general model parameter sets using group-wise 5-fold CV.
        Selects by lowest mean Bray-Curtis, then lowest std.
        Returns a DataFrame of results sorted by (mean, std).
        """
        import copy
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data

        X, y = data_loader.prepare_features_targets()
        groups = combined.loc[X.index, group_by]

        results = []
        for idx, params in enumerate(param_list, start=1):
            print(f"\n[Grid-General] {idx}/{len(param_list)} params={params}")
            gkf = GroupKFold(n_splits=n_splits)
            fold_metrics: List[Dict[str, float]] = []

            for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
                print(f"  Fold {fold_num}/{n_splits}")
                X_train_raw = X.iloc[train_idx].copy(); y_train = y.iloc[train_idx].copy()
                X_test_raw = X.iloc[test_idx].copy(); y_test = y.iloc[test_idx].copy()

                preproc = DataPreprocessor()
                X_train_dt = preproc.transform_datetime_features(X_train_raw, fit=True)
                X_train_enc = preproc.encode_categorical_features(X_train_dt)
                X_train_scaled = preproc.scale_features(X_train_enc, fit=True)

                X_test_dt = preproc.transform_datetime_features(X_test_raw, fit=False)
                X_test_enc = preproc.encode_categorical_features(X_test_dt)
                X_test_scaled = preproc.scale_features(X_test_enc, fit=False)

                cfg = copy.deepcopy(base_config)
                cfg['models']['general']['params'].update(params)
                model = GeneralModel(cfg)
                model.train(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)

                metrics = self.evaluate_predictions(y_test.values, y_pred, model_name=f"Grid General Fold {fold_num}")
                fold_metrics.append(metrics)

            # Aggregate per-param
            bc_values = np.array([m['bray_curtis_distance'] for m in fold_metrics])
            bc_mean = float(bc_values.mean()); bc_std = float(bc_values.std(ddof=1)) if len(bc_values) > 1 else 0.0
            avg_all = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
            results.append({
                'params': params,
                'bray_curtis_mean': bc_mean,
                'bray_curtis_std': bc_std,
                **{f'avg_{k}': v for k, v in avg_all.items()}
            })

        df = pd.DataFrame(results)
        df = df.sort_values(by=['bray_curtis_mean', 'bray_curtis_std']).reset_index(drop=True)
        print("\n=== Grid Search (General Model) Summary ===")
        print(df[['bray_curtis_mean','bray_curtis_std','params']])
        self.metrics['General Model (Grid Search)'] = df.to_dict(orient='records')
        return df 

    def grid_search_seasonal(self,
                             data_loader,
                             base_config: Dict[str, Any],
                             param_list: List[Dict[str, Any]],
                             n_splits: int = 4,
                             group_by: str = 'baboon_id') -> pd.DataFrame:
        """
        Grid search for Seasonal model. For each param set, perform per-season GroupKFold (K=4)
        grouped by baboon_id (fallback to social_group), aggregate metrics across all season folds.
        Rank by lowest mean Bray-Curtis, then lowest std.
        """
        import copy
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data

        # Fallback group key
        if group_by not in combined.columns:
            group_by = 'social_group'

        X_all, y_all = data_loader.prepare_features_targets()
        seasons = combined['season'].unique()

        results = []
        for pidx, params in enumerate(param_list, start=1):
            print(f"\n[Grid-Seasonal] {pidx}/{len(param_list)} params={params}")
            fold_metrics_all: List[Dict[str, float]] = []

            for season in seasons:
                print(f"  Season={season} | GroupKFold K={n_splits} group_by={group_by}")
                season_mask = combined['season'] == season
                X = X_all.loc[season_mask].copy()
                y = y_all.loc[season_mask].copy()
                groups = combined.loc[X.index, group_by]

                gkf = GroupKFold(n_splits=n_splits)
                for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
                    print(f"    Fold {fold_num}/{n_splits}")
                    X_train_raw = X.iloc[train_idx].copy(); y_train = y.iloc[train_idx].copy()
                    X_test_raw = X.iloc[test_idx].copy(); y_test = y.iloc[test_idx].copy()

                    preproc = DataPreprocessor()
                    X_train_dt = preproc.transform_datetime_features(X_train_raw, fit=True)
                    X_train_enc = preproc.encode_categorical_features(X_train_dt)
                    X_train_scaled = preproc.scale_features(X_train_enc, fit=True)

                    X_test_dt = preproc.transform_datetime_features(X_test_raw, fit=False)
                    X_test_enc = preproc.encode_categorical_features(X_test_dt)
                    X_test_scaled = preproc.scale_features(X_test_enc, fit=False)

                    cfg = copy.deepcopy(base_config)
                    # Apply same seasonal params to seasonal branch
                    cfg['models']['seasonal']['dry_season']['params'].update(params)
                    model = SeasonalModel(cfg)
                    model.train(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)

                    metrics = self.evaluate_predictions(y_test.values, y_pred, model_name=f"Seasonal {season} Fold {fold_num}")
                    fold_metrics_all.append(metrics)

            # Aggregate across seasons and folds
            if not fold_metrics_all:
                continue
            bc_values = np.array([m['bray_curtis_distance'] for m in fold_metrics_all])
            bc_mean = float(bc_values.mean()); bc_std = float(bc_values.std(ddof=1)) if len(bc_values) > 1 else 0.0
            avg_all = {k: float(np.mean([m[k] for m in fold_metrics_all])) for k in fold_metrics_all[0].keys()}
            results.append({
                'params': params,
                'bray_curtis_mean': bc_mean,
                'bray_curtis_std': bc_std,
                **{f'avg_{k}': v for k, v in avg_all.items()}
            })

        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values(by=['bray_curtis_mean', 'bray_curtis_std']).reset_index(drop=True)
            print("\n=== Grid Search (Seasonal Model) Summary ===")
            print(df[['bray_curtis_mean','bray_curtis_std','params']])
        self.metrics['Seasonal Model (Grid Search)'] = df.to_dict(orient='records') if not df.empty else []
        return df 

    def grid_search_timeseries(self,
                               data_loader,
                               base_config: Dict[str, Any],
                               param_list: List[Dict[str, Any]],
                               n_folds: int = 3) -> pd.DataFrame:
        """
        Grid search for TimeSeries model using anchored expanding-window CV (3 folds).
        Parameters in each dict can include keys under models.timeseries.params.
        Ranks by lowest mean Bray-Curtis, then lowest std.
        """
        import copy
        import numpy as np
        import pandas as pd

        if data_loader.combined_data is None:
            data_loader.merge_data()
        combined = data_loader.combined_data.copy()
        combined['collection_date'] = pd.to_datetime(combined['collection_date'])

        # Prepare shared structures
        entities = {eid: df.sort_values('collection_date').copy() for eid, df in combined.groupby('baboon_id')}
        metadata_features = data_loader.get_metadata_features()
        microbiome_cols = data_loader.get_microbiome_columns()

        # Global cut dates for anchored folds
        dates_sorted = combined['collection_date'].sort_values()
        T1 = dates_sorted.quantile(0.25)
        T2 = dates_sorted.quantile(0.50)
        T3 = dates_sorted.quantile(0.75)
        cuts = [T1, T2, T3]

        def build_sequences(entities_dict, preproc: DataPreprocessor, fit_preproc: bool, date_upper: pd.Timestamp,
                            target_in_range: Tuple[pd.Timestamp, pd.Timestamp] | None, sequence_length: int):
            X_list = []; y_list = []
            # Fit encoders/scaler on union of train features
            if fit_preproc:
                all_feats = []
                for df in entities_dict.values():
                    df2 = df[df['collection_date'] <= date_upper]
                    if len(df2) >= (sequence_length + 1):
                        all_feats.append(df2[metadata_features])
                if all_feats:
                    feats_concat = pd.concat(all_feats, ignore_index=True)
                    feats_dt = preproc.transform_datetime_features(feats_concat, fit=True)
                    _ = preproc.encode_categorical_features(feats_dt)
                    _ = preproc.scale_features(_, fit=True)
            Y_by_sample = data_loader.train_data.set_index('sample')[microbiome_cols]
            for df in entities_dict.values():
                df = df[df['collection_date'] <= date_upper]
                if len(df) < (sequence_length + 1):
                    continue
                feats_dt = preproc.transform_datetime_features(df[metadata_features].copy(), fit=False)
                feats_enc = preproc.encode_categorical_features(feats_dt)
                feats_scaled = preproc.scale_features(feats_enc, fit=False)
                for i in range(len(df) - sequence_length):
                    target_row = df.iloc[i + sequence_length]
                    tdate = target_row['collection_date']
                    if target_in_range is not None:
                        lo, hi = target_in_range
                        if not (tdate > lo and tdate <= hi):
                            continue
                    X_seq = feats_scaled.iloc[i:i+sequence_length].values
                    y_vec = Y_by_sample.loc[target_row['sample']].values
                    y_vec = np.maximum(y_vec, 0); y_vec = y_vec / (y_vec.sum() + 1e-12)
                    X_list.append(X_seq); y_list.append(y_vec)
            if not X_list:
                return None, None
            return np.array(X_list), np.array(y_list)

        results = []
        for pidx, params in enumerate(param_list, start=1):
            print(f"\n[Grid-TimeSeries] {pidx}/{len(param_list)} params={params}")
            cfg = copy.deepcopy(base_config)
            cfg['models']['timeseries']['params'].update(params)
            seq_len = cfg['models']['timeseries']['params']['sequence_length']

            fold_metrics: List[Dict[str, float]] = []
            for k in range(n_folds):
                train_end = cuts[k]
                val_end = cuts[k+1] if k+1 < len(cuts) else None
                if val_end is None:
                    break
                print(f"  Fold {k+1}/{n_folds}: train_end<= {train_end.date()} | val in ({train_end.date()}, {val_end.date()}]")
                preproc = DataPreprocessor()
                X_train, y_train = build_sequences(entities, preproc, True, train_end, None, seq_len)
                X_val, y_val = build_sequences(entities, preproc, False, val_end, (train_end, val_end), seq_len)
                if X_train is None or X_val is None:
                    print("    Skipping fold (insufficient sequences)")
                    continue
                ts_model = TimeSeriesModel(cfg)
                ts_model.train(X_train, y_train, X_val, y_val)
                y_pred = ts_model.predict(X_val)
                metrics = self.evaluate_predictions(y_val, y_pred, model_name=f"TimeSeries Grid Fold {k+1}")
                fold_metrics.append(metrics)

            if not fold_metrics:
                continue
            bc_values = np.array([m['bray_curtis_distance'] for m in fold_metrics])
            bc_mean = float(bc_values.mean()); bc_std = float(bc_values.std(ddof=1)) if len(bc_values) > 1 else 0.0
            avg_all = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0].keys()}
            results.append({
                'params': params,
                'bray_curtis_mean': bc_mean,
                'bray_curtis_std': bc_std,
                **{f'avg_{k}': v for k, v in avg_all.items()}
            })

        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values(by=['bray_curtis_mean', 'bray_curtis_std']).reset_index(drop=True)
            print("\n=== Grid Search (Time Series Model) Summary ===")
            print(df[['bray_curtis_mean','bray_curtis_std','params']])
        self.metrics['Time Series Model (Grid Search)'] = df.to_dict(orient='records') if not df.empty else []
        return df 