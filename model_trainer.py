# model_trainer.py
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier # Using Classifier
from sklearn.linear_model import PoissonRegressor # Keep for potential future use
from sklearn.metrics import make_scorer, log_loss, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder # Keep if any features need it internally
from sklearn.multioutput import MultiOutputClassifier, ClassifierChain # Keep for potential future use
from sklearn.utils import compute_sample_weight
import joblib
import os
import logging
import time
from collections import Counter
from itertools import product

try: from imblearn.over_sampling import SMOTE; SMOTE_INSTALLED = True
except ImportError: SMOTE_INSTALLED = False; logging.warning("imblearn 未安裝。 SMOTE 平衡不可用。")
try: import xgboost as xgb; XGBOOST_INSTALLED = True
except ImportError: XGBOOST_INSTALLED = False; logging.warning("xgboost 未安裝。 XGBoost 模型不可用。")
try: import config
except ModuleNotFoundError: exit("錯誤：無法找到 config.py。")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- time_based_split (保持不變) ---
def time_based_split(df, date_col='Date', split_date=config.TEST_SPLIT_DATE):
    if date_col not in df.columns: raise ValueError(f"Missing date column: {date_col}")
    try:
        # Ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        # Drop rows where date conversion failed
        df = df.dropna(subset=[date_col])
        if df.empty: raise ValueError("No valid dates after conversion and NaN drop.")
    except Exception as e:
        raise ValueError(f"Error processing date column '{date_col}': {e}")

    df = df.sort_values(by=date_col)
    try:
        split_timestamp = pd.to_datetime(split_date)
    except Exception as e:
        raise ValueError(f"Invalid split_date format '{split_date}': {e}")

    train_df = df[df[date_col] < split_timestamp].copy()
    test_df = df[df[date_col] >= split_timestamp].copy()

    if train_df.empty: logging.warning(f"時間分割後訓練集為空 (分割日期: {split_date})。")
    if test_df.empty: logging.warning(f"時間分割後測試集為空 (分割日期: {split_date})。")
    # Allow empty sets but log warning. Raise error only if both are empty? Or handle upstream.
    if train_df.empty and test_df.empty: raise ValueError("時間分割導致訓練集和測試集都為空。")

    return train_df, test_df


# --- evaluate_classification_model (最終修復版) ---
def evaluate_classification_model(y_true_scores, y_pred_top_n, y_pred_probs_df, labels):
    """評估分類模型性能 (準確率, TopN覆蓋率, LogLoss) - 最終修復版"""
    results = {}; logging.info("評估分類模型性能...")
    # Ensure inputs are pandas Series/DataFrame with matching index if possible
    if not isinstance(y_true_scores, pd.Series): y_true_scores = pd.Series(y_true_scores)
    if y_pred_top_n is not None and not isinstance(y_pred_top_n, pd.DataFrame): logging.warning("y_pred_top_n not DataFrame"); y_pred_top_n=None
    if y_pred_probs_df is not None and not isinstance(y_pred_probs_df, pd.DataFrame): logging.warning("y_pred_probs_df not DataFrame"); y_pred_probs_df=None

    common_idx = y_true_scores.index
    if y_pred_top_n is not None: common_idx = common_idx.intersection(y_pred_top_n.index)
    if y_pred_probs_df is not None: common_idx = common_idx.intersection(y_pred_probs_df.index)

    if common_idx.empty:
        logging.error("無法評估：真實值和預測值之間無共同索引。")
        return {'CorrectScoreAcc': np.nan, 'Top3_Coverage': np.nan, 'Top5_Coverage': np.nan, 'LogLoss': np.nan, 'LowScoreAcc_Top1': np.nan}

    y_true_aligned = y_true_scores.loc[common_idx]
    y_pred_top_n_aligned = y_pred_top_n.loc[common_idx] if y_pred_top_n is not None else None
    y_pred_probs_df_aligned = y_pred_probs_df.loc[common_idx] if y_pred_probs_df is not None else None

    logging.info(f"評估基於 {len(common_idx)} 個對齊樣本。")

    # 1. Top 1 Accuracy
    top1_pred_scores = None
    results['CorrectScoreAcc'] = np.nan # Initialize
    if y_pred_top_n_aligned is not None and 'Score1' in y_pred_top_n_aligned.columns:
        top1_pred_scores = y_pred_top_n_aligned['Score1']
        try:
            acc_top1 = accuracy_score(y_true_aligned, top1_pred_scores)
            logging.info(f"  Top 1 Accuracy: {acc_top1:.4f}")
            results['CorrectScoreAcc'] = acc_top1
        except Exception as e_acc: logging.warning(f"計算 Top 1 Acc 出錯: {e_acc}")
    else: logging.warning("無法計算 Top 1 Acc (缺少 'Score1' 列或 y_pred_top_n)。")

    # 2. Top N Coverage
    for n in [3, 5]:
        results[f'Top{n}_Coverage'] = np.nan # Initialize
        score_cols_n = [f'Score{i+1}' for i in range(n)]
        if y_pred_top_n_aligned is not None and all(col in y_pred_top_n_aligned.columns for col in score_cols_n):
            try:
                # Check if true score is within the top N predicted scores for each row
                top_n_preds_set = [set(row) for row in y_pred_top_n_aligned[score_cols_n].itertuples(index=False, name=None)]
                covered = [true_score in pred_set for true_score, pred_set in zip(y_true_aligned, top_n_preds_set)]
                coverage_rate = np.mean(covered)
                logging.info(f"  Top {n} Coverage: {coverage_rate:.4f}")
                results[f'Top{n}_Coverage'] = coverage_rate
            except Exception as e_cov: logging.warning(f"計算 Top {n} Coverage 出錯: {e_cov}")
        else: logging.warning(f"缺少 Top {n} 列，無法計算覆蓋率。")

    # 3. Log Loss
    results['LogLoss'] = np.nan # Initialize
    if y_pred_probs_df_aligned is not None and labels:
        try:
            # Ensure probability columns match the provided labels
            available_labels = [l for l in labels if l in y_pred_probs_df_aligned.columns]
            if not available_labels: raise ValueError("No matching labels found in probability columns.")
            # Filter true scores to only include those present in the labels
            valid_true_mask = y_true_aligned.isin(available_labels)
            y_true_filtered = y_true_aligned[valid_true_mask]
            y_pred_probs_filtered = y_pred_probs_df_aligned.loc[valid_true_mask, available_labels]

            if not y_true_filtered.empty and not y_pred_probs_filtered.empty:
                # Check for invalid probabilities (NaN, Inf, negative)
                if y_pred_probs_filtered.isnull().any().any() or np.isinf(y_pred_probs_filtered.values).any() or (y_pred_probs_filtered < 0).any().any():
                     logging.warning("LogLoss 計算前發現無效概率值(NaN/Inf/<0)。嘗試清理...")
                     y_pred_probs_filtered = y_pred_probs_filtered.replace([np.inf, -np.inf], np.nan)
                     # Fill NaNs - strategy: assign very small probability or distribute missing mass
                     # Simple fill with small value and renormalize:
                     y_pred_probs_filtered = y_pred_probs_filtered.fillna(1e-15)
                     y_pred_probs_filtered = y_pred_probs_filtered.clip(1e-15, 1 - 1e-15) # Clip after fill
                     # Renormalize rows
                     row_sums = y_pred_probs_filtered.sum(axis=1)
                     y_pred_probs_filtered = y_pred_probs_filtered.div(row_sums, axis=0)


                logloss = log_loss(y_true_filtered, y_pred_probs_filtered, labels=available_labels)
                logging.info(f"  Log Loss (基於 {len(y_true_filtered)} 個有效樣本): {logloss:.4f}")
                results['LogLoss'] = logloss
            else:
                logging.warning("無有效對齊數據計算 LogLoss (可能所有真實標籤都不在預測標籤內)。")
        except ValueError as ve: logging.warning(f"計算 LogLoss 出錯 (標籤或值問題?): {ve}")
        except Exception as e_ll: logging.warning(f"計算 LogLoss 未知錯誤: {e_ll}")
    else:
        logging.warning("無概率預測 (y_pred_probs_df) 或標籤 (labels)，無法計算 LogLoss。")


    # 4. 低比分準確率 (Top 1)
    results['LowScoreAcc_Top1'] = np.nan # Initialize
    low_scores = ['0-0', '1-0', '0-1', '1-1']
    mask_low = y_true_aligned.isin(low_scores)
    if mask_low.any() and top1_pred_scores is not None:
        y_true_low = y_true_aligned[mask_low]
        top1_pred_low = top1_pred_scores[mask_low] # Align using the mask
        try:
            acc_low = accuracy_score(y_true_low, top1_pred_low)
            logging.info(f"  Low Score Acc (Top 1, {mask_low.sum()} samples): {acc_low:.4f}")
            results['LowScoreAcc_Top1'] = acc_low
        except Exception as e: logging.warning(f"計算 Low Score Acc 出錯: {e}")
    elif top1_pred_scores is None:
         logging.warning("無法計算 Low Score Acc，因為 Top 1 預測不可用。")

    return results


# --- convert_goals_to_categorical (保持不變) ---
def convert_goals_to_categorical(goals_series, max_goals=config.CLASSIFICATION_MAX_GOALS):
    """Clips goals to max_goals and converts to integer categories 0 to max_goals."""
    if not isinstance(goals_series, pd.Series):
        goals_series = pd.Series(goals_series)
    # Fill NaNs before clipping, e.g., with -1, then handle clipping appropriately
    # Or decide how to handle NaNs earlier in the pipeline
    return np.clip(goals_series.fillna(0), 0, max_goals).astype(int)


# --- 模型訓練主函數 (最終修復版) ---
def train_evaluate_optimize_model(df_processed, features, model_type='xgboost_classifier', optimize=False, apply_balancing=False, balancing_method='sample_weight'):
    """訓練多分類模型，生成概率和 TopN 預測 - 最終修復版"""
    logging.info(f"--- 開始處理模型: {model_type} (優化:{optimize}, 平衡:{apply_balancing}-{balancing_method if apply_balancing else '無'}) ---")
    target_cols = config.TARGET_COLS
    random_seed = config.RANDOM_SEED
    output_folder = config.OUTPUT_FOLDER
    max_goals = config.CLASSIFICATION_MAX_GOALS; num_classes = max_goals + 1

    # --- 輸入驗證 ---
    if df_processed is None or df_processed.empty: logging.error("Input DataFrame empty."); return None, None, None, None
    if not features: logging.error("Feature list empty."); return None, None, None, None
    missing_features = [f for f in features if f not in df_processed.columns]
    if missing_features: logging.error(f"Missing features in DataFrame: {missing_features}"); return None, None, None, None
    if not all(t in df_processed.columns for t in target_cols): logging.error(f"Missing target columns: {[t for t in target_cols if t not in df_processed.columns]}"); return None, None, None, None

    # --- 時間分割 ---
    try:
        train_val_df, test_df = time_based_split(df_processed, date_col='Date', split_date=config.TEST_SPLIT_DATE)
        if train_val_df.empty or test_df.empty:
             logging.error("時間分割後訓練集或測試集為空，無法繼續。")
             return None, None, None, None

        X_train_val_orig = train_val_df[features]; y_train_val_orig = train_val_df[target_cols]
        X_test_orig = test_df[features]; y_test_orig = test_df[target_cols]
        logging.info(f"原始 訓練/驗證集: {X_train_val_orig.shape}, 測試集: {X_test_orig.shape}")
    except ValueError as e: logging.error(f"數據分割失敗: {e}"); return None, None, None, None
    except Exception as e_split: logging.error(f"數據分割時發生未知錯誤: {e_split}"); return None, None, None, None

    # Impute NaNs and handle Infs after splitting to avoid data leakage from test set median
    train_median = X_train_val_orig.median().fillna(0) # Calculate median only on train/val
    X_train_val = X_train_val_orig.replace([np.inf,-np.inf],np.nan).fillna(train_median)
    X_test = X_test_orig.replace([np.inf,-np.inf],np.nan).fillna(train_median) # Use train median for test set

    # Final check for NaNs
    if X_train_val.isnull().any().any(): logging.warning("訓練數據填充後仍有 NaN，強制填充 0。"); X_train_val = X_train_val.fillna(0)
    if X_test.isnull().any().any(): logging.warning("測試數據填充後仍有 NaN，強制填充 0。"); X_test = X_test.fillna(0)


    # --- 目標轉換與平衡準備 ---
    # Convert target goals to categorical labels (0 to max_goals)
    y_train_fthg_cat = convert_goals_to_categorical(y_train_val_orig['FTHG'], max_goals)
    y_train_ftag_cat = convert_goals_to_categorical(y_train_val_orig['FTAG'], max_goals)
    # Create combined score string for balancing and evaluation
    y_test_scores = y_test_orig['FTHG'].astype(int).astype(str)+'-'+y_test_orig['FTAG'].astype(int).astype(str)
    y_train_scores = y_train_val_orig['FTHG'].astype(int).astype(str)+'-'+y_train_val_orig['FTAG'].astype(int).astype(str)

    X_train_final = X_train_val.copy(); y_train_fthg_final = y_train_fthg_cat.copy(); y_train_ftag_final = y_train_ftag_cat.copy()
    sample_weights = None; fit_params_fthg = {}; fit_params_ftag = {}

    # --- 數據平衡 ---
    if apply_balancing:
        logging.info(f"應用數據平衡策略: {balancing_method}")
        if balancing_method.lower() == 'smote' and SMOTE_INSTALLED:
             try:
                 logging.info(f"使用 SMOTE (k={config.SMOTE_K_NEIGHBORS})...")
                 # SMOTE requires numeric labels, can't directly use score strings.
                 # Apply SMOTE to each target variable separately? Or use MultiOutput SMOTE?
                 # Applying separately might distort correlations between FTHG and FTAG.
                 # Let's try applying to the combined score string if possible (needs encoding).
                 # Or, more simply, apply to FTHG and FTAG categories independently.

                 # Independent SMOTE on FTHG and FTAG
                 smote_fthg = SMOTE(random_state=random_seed, k_neighbors=config.SMOTE_K_NEIGHBORS) # Use default strategy or specify
                 X_train_smote_fthg, y_train_fthg_final = smote_fthg.fit_resample(X_train_val, y_train_fthg_cat)
                 logging.info(f"SMOTE 後 FTHG 數據維度: {X_train_smote_fthg.shape}")

                 smote_ftag = SMOTE(random_state=random_seed + 1, k_neighbors=config.SMOTE_K_NEIGHBORS) # Use different seed?
                 # Fit SMOTE FTAG only on the original X_train_val indices to avoid issues if SMOTE added samples for FTHG
                 # This is tricky. A better approach might be needed for multi-output SMOTE.
                 # For now, fit on original X and y_ftag
                 X_train_smote_ftag, y_train_ftag_final = smote_ftag.fit_resample(X_train_val, y_train_ftag_cat)
                 logging.info(f"SMOTE 後 FTAG 數據維度: {X_train_smote_ftag.shape}")

                 # Issue: X_train_smote_fthg and X_train_smote_ftag might have different indices and sizes.
                 # Using independent SMOTE this way isn't ideal for paired targets.
                 # Reverting to sample weighting as the primary method if SMOTE is complex.
                 logging.warning("獨立 SMOTE 對多目標有問題，建議使用 'sample_weight' 或實現多目標 SMOTE。回退到不平衡。")
                 apply_balancing = False # Fallback if SMOTE implementation is problematic
                 X_train_final = X_train_val; y_train_fthg_final = y_train_fthg_cat; y_train_ftag_final = y_train_ftag_cat # Reset

             except Exception as e_smote: logging.error(f"SMOTE 失敗: {e_smote}"); apply_balancing = False # Revert on error

        # Use sample weighting (more robust for multi-output without complex SMOTE)
        if apply_balancing and balancing_method.lower() == 'sample_weight':
            logging.info("計算樣本權重...");
            try:
                score_weights_map = config.SCORE_WEIGHTS
                default_weight = score_weights_map.get('default', 1.0)
                # Map the combined score string to weights
                sample_weights = y_train_scores.map(score_weights_map).fillna(default_weight).values
                if sample_weights is not None and len(sample_weights) == len(X_train_final):
                     fit_params_fthg['sample_weight'] = sample_weights
                     fit_params_ftag['sample_weight'] = sample_weights
                     logging.info(f"已生成樣本權重 (長度: {len(sample_weights)})")
                else:
                     logging.error("樣本權重計算失敗或長度不匹配。")
                     apply_balancing = False # Revert
            except Exception as e_sw: logging.error(f"計算樣本權重失敗: {e_sw}")
        elif apply_balancing: # Method specified but not smote/sample_weight or SMOTE failed
            logging.warning(f"不支持或失敗的平衡方法: {balancing_method}，跳過平衡。")
            apply_balancing = False
    else: logging.info("未啟用數據平衡。")

    # --- 定義模型 ---
    model_fthg = None; model_ftag = None; param_grid_fthg = None; param_grid_ftag = None
    model_base_name = model_type.replace('_classifier', '')

    if model_type.lower() == 'xgboost_classifier':
        if not XGBOOST_INSTALLED:
             logging.error("XGBoost 未安裝，無法訓練 xgboost_classifier。"); return None, None, None, None
        model_fthg = xgb.XGBClassifier(objective='multi:softprob', num_class=num_classes, eval_metric='mlogloss', use_label_encoder=False, random_state=random_seed, n_jobs=-1, tree_method='hist')
        model_ftag = xgb.XGBClassifier(objective='multi:softprob', num_class=num_classes, eval_metric='mlogloss', use_label_encoder=False, random_state=random_seed, n_jobs=-1, tree_method='hist') # Add +1 for seed?
        if isinstance(config.XGB_CLASSIFIER_PARAM_GRID, dict):
            param_grid_fthg = config.XGB_CLASSIFIER_PARAM_GRID.copy()
            param_grid_ftag = config.XGB_CLASSIFIER_PARAM_GRID.copy()
        else:
            logging.warning("config.XGB_CLASSIFIER_PARAM_GRID 不是字典，無法優化。")
            optimize = False

    elif model_type.lower() == 'randomforest_classifier':
         model_fthg = RandomForestClassifier(n_estimators=100, random_state=random_seed, n_jobs=-1, class_weight='balanced' if apply_balancing and balancing_method!='sample_weight' else None)
         model_ftag = RandomForestClassifier(n_estimators=100, random_state=random_seed+1, n_jobs=-1, class_weight='balanced' if apply_balancing and balancing_method!='sample_weight' else None)
         # Define param grid for RF if needed for optimization
         param_grid_fthg = { # Example grid
             'n_estimators': [100, 200, 400], 'max_depth': [10, 20, None],
             'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 3, 5]
         }
         param_grid_ftag = param_grid_fthg.copy()
         if not isinstance(config.RF_CLASSIFIER_PARAM_GRID, dict): # Check if a specific RF grid exists
             logging.warning("Using example RandomForest param grid.")
         else:
              param_grid_fthg = config.RF_CLASSIFIER_PARAM_GRID.copy()
              param_grid_ftag = config.RF_CLASSIFIER_PARAM_GRID.copy()


    else: logging.error(f"不支持的模型類型: {model_type}"); return None, None, None, None

    # --- 訓練/優化 ---
    best_model_fthg = None; best_model_ftag = None
    optimised_suffix = "_opt" if optimize else "_base"
    # Ensure y_train targets are aligned with X_train_final's index if SMOTE wasn't used properly
    if X_train_final.index.equals(y_train_fthg_final.index) and X_train_final.index.equals(y_train_ftag_final.index):
         logging.debug("X 和 y 索引匹配。")
    else:
         logging.warning("X_train_final 和 y_train 索引不匹配！嘗試重新對齊...")
         common_idx_train = X_train_final.index.intersection(y_train_fthg_cat.index).intersection(y_train_ftag_cat.index)
         X_train_final = X_train_final.loc[common_idx_train]
         y_train_fthg_final = y_train_fthg_cat.loc[common_idx_train]
         y_train_ftag_final = y_train_ftag_cat.loc[common_idx_train]
         # Also realign sample weights if used
         if 'sample_weight' in fit_params_fthg:
             sample_weights = pd.Series(sample_weights, index=y_train_scores.index) # Assume original index
             sample_weights_aligned = sample_weights.loc[common_idx_train].values
             fit_params_fthg['sample_weight'] = sample_weights_aligned
             fit_params_ftag['sample_weight'] = sample_weights_aligned
         logging.info(f"重新對齊後訓練數據維度: {X_train_final.shape}")


    models_to_process = {'FTHG': (model_fthg, param_grid_fthg, y_train_fthg_final, fit_params_fthg),
                         'FTAG': (model_ftag, param_grid_ftag, y_train_ftag_final, fit_params_ftag)}

    for target_name, (model, param_grid, y_train, fit_params) in models_to_process.items():
        logging.info(f"\n--- 正在處理目標: {target_name} ---")
        current_best_model = None
        if optimize and param_grid and model is not None and model_type.lower() == config.MODEL_TO_OPTIMIZE:
            logging.info(f"開始對 {target_name} 的 {model_type} 進行超參數隨機搜索...")
            start_time = time.time(); tscv = TimeSeriesSplit(n_splits=config.CV_FOLDS)
            # Define scorer (negative log loss for multi-class)
            scorer = 'neg_log_loss'

            # Use RandomizedSearchCV
            random_search = RandomizedSearchCV(estimator=model, param_distributions=param_grid,
                                               n_iter=config.N_ITER_RANDOM_SEARCH, cv=tscv, scoring=scorer,
                                               n_jobs=-1, random_state=random_seed, verbose=1, error_score='raise')
            try:
                # Pass fit_params (like sample_weight) to the fit method of RandomizedSearchCV
                random_search.fit(X_train_final, y_train, **fit_params)
                logging.info(f"{target_name} 搜索完成。最佳分數 ({scorer}): {random_search.best_score_:.4f}")
                logging.info(f"{target_name} 最佳參數: {random_search.best_params_}")
                current_best_model = random_search.best_estimator_
            except Exception as e_search:
                 logging.error(f"{target_name} 隨機搜索失敗: {e_search}")
                 logging.info(f"由於搜索失敗，將使用默認參數訓練 {target_name}。")
                 try:
                     # Fallback to fitting the base model
                     model.fit(X_train_final, y_train, **fit_params)
                     current_best_model = model
                 except Exception as e_ft: logging.error(f"{target_name} 默認訓練也失敗: {e_ft}"); current_best_model = None
            end_time = time.time(); logging.info(f"{target_name} 優化/訓練耗時: {end_time - start_time:.2f} 秒")
        else: # Not optimizing this model or optimize=False
             logging.info(f"開始訓練 {target_name} 的 {model_type} 模型 (基礎參數)...")
             start_time = time.time()
             try:
                 model.fit(X_train_final, y_train, **fit_params) # Use fit_params here too!
                 current_best_model = model
             except Exception as e_train: logging.error(f"{target_name} 基礎訓練出錯: {e_train}"); current_best_model = None
             end_time = time.time(); logging.info(f"訓練耗時: {end_time - start_time:.2f} 秒")

        # Save the best model found (either from search or basic training)
        if current_best_model is not None:
            if target_name == 'FTHG': best_model_fthg = current_best_model
            else: best_model_ftag = current_best_model
            # Define model filename
            model_filename = os.path.join(output_folder, f'{model_base_name}_{target_name}{optimised_suffix}_model.joblib');
            try:
                joblib.dump(current_best_model, model_filename);
                logging.info(f"{target_name} 模型已保存至: {model_filename}")
            except Exception as e: logging.error(f"保存 {target_name} 模型失敗: {e}")
        else:
            logging.error(f"未能成功訓練或確定 {target_name} 的最終模型！管道可能無法繼續。")
            # Decide whether to return immediately or try FTAG if FTHG failed
            return None, None, None, None # Exit if any model fails critical training

    # --- 保存特徵列表 ---
    if best_model_fthg and best_model_ftag:
        features_filename = os.path.join(output_folder, f'{model_base_name}_features.joblib')
        try:
            joblib.dump(features, features_filename); # Save the list of features used for training
            logging.info(f"特徵列表 ({len(features)} 個) 已保存至: {features_filename}")
        except Exception as e: logging.error(f"保存特徵列表失敗: {e}")
    else:
        logging.warning("模型訓練不完整 (FTHG 或 FTAG 失敗)，未保存特徵列表。")
        # If models failed, we should probably return here anyway
        return None, None, None, None

    # --- 生成概率和 TopN 預測 ---
    y_pred_probs_fthg = None; y_pred_probs_ftag = None
    all_score_probs_df = None; top_n_scores_df = None
    evaluation_results = None

    if best_model_fthg and best_model_ftag:
        logging.info("在測試集上生成進球概率...")
        try:
            y_pred_probs_fthg = best_model_fthg.predict_proba(X_test)
            y_pred_probs_ftag = best_model_ftag.predict_proba(X_test)

            # Combine probabilities for each possible score
            possible_scores = list(product(range(num_classes), range(num_classes)))
            score_labels = [f"{i}-{j}" for i, j in possible_scores]
            all_score_probs = np.zeros((len(X_test), len(possible_scores)))

            for idx, (hg_probs, ag_probs) in enumerate(zip(y_pred_probs_fthg, y_pred_probs_ftag)):
                 for score_idx, (i, j) in enumerate(possible_scores):
                      if i < len(hg_probs) and j < len(ag_probs):
                           p_hg = hg_probs[i]
                           p_ag = ag_probs[j]
                           all_score_probs[idx, score_idx] = p_hg * p_ag
                      else: # Should not happen if num_classes is correct
                           all_score_probs[idx, score_idx] = 0

            all_score_probs_df = pd.DataFrame(all_score_probs, index=X_test.index, columns=score_labels)

            # Normalize probabilities to sum to 1
            row_sums_init = all_score_probs_df.sum(axis=1)
            non_zero_rows_init = row_sums_init > 1e-9
            all_score_probs_df.loc[non_zero_rows_init] = all_score_probs_df.loc[non_zero_rows_init].div(row_sums_init[non_zero_rows_init], axis=0)
            # Handle zero-sum rows (assign uniform)
            zero_rows_init = ~non_zero_rows_init
            if zero_rows_init.any():
                 logging.warning(f"發現 {zero_rows_init.sum()} 行初始概率總和為 0，將設為均勻分佈。")
                 all_score_probs_df.loc[zero_rows_init] = 1.0 / len(score_labels)


            # 後處理：校正 1-1 概率 (Optional)
            if '1-1' in all_score_probs_df.columns and config.CORRECT_1_1_PROB_FACTOR < 1.0:
                logging.info(f"校正 '1-1' 概率 (因子: {config.CORRECT_1_1_PROB_FACTOR})...")
                all_score_probs_df['1-1'] *= config.CORRECT_1_1_PROB_FACTOR
                # Re-normalize after correction
                row_sums_corrected = all_score_probs_df.sum(axis=1)
                non_zero_rows = row_sums_corrected > 1e-9
                all_score_probs_df.loc[non_zero_rows] = all_score_probs_df.loc[non_zero_rows].div(row_sums_corrected[non_zero_rows], axis=0)
                # Handle zero-sum rows again if correction made them zero
                zero_rows = ~non_zero_rows
                if zero_rows.any():
                     logging.warning(f"發現 {zero_rows.sum()} 行校正後概率總和為 0，將設為均勻分佈。")
                     all_score_probs_df.loc[zero_rows] = 1.0 / len(score_labels)


            # 獲取 Top N 預測
            logging.info(f"生成 Top {config.TOP_N_SCORES} 比分預測...")
            top_n = config.TOP_N_SCORES
            # Use numpy's argsort for efficiency
            probs_for_sort = all_score_probs_df.fillna(0).values # Ensure no NaNs before sorting
            top_n_indices = np.argsort(-probs_for_sort, axis=1)[:, :top_n]
            # Get the score labels corresponding to the top indices
            top_n_scores = np.array(score_labels)[top_n_indices]
            # Get the probabilities corresponding to the top scores
            # Use np.take_along_axis for efficient gathering
            top_n_probs = np.take_along_axis(probs_for_sort, top_n_indices, axis=1)

            # Create the Top N DataFrame
            top_n_data = {}
            for i in range(top_n):
                top_n_data[f'Score{i+1}'] = top_n_scores[:, i]
                top_n_data[f'Prob{i+1}'] = top_n_probs[:, i]
            top_n_scores_df = pd.DataFrame(top_n_data, index=X_test.index)

            # 保存預測結果
            try:
                prob_path = getattr(config, 'PREDICTIONS_PROB_PATH', os.path.join(output_folder, 'predictions_probabilities.csv'))
                all_score_probs_df.to_csv(prob_path, encoding='utf-8-sig')
                logging.info(f"概率預測已保存至: {prob_path}")
            except Exception as e: logging.warning(f"保存概率失敗: {e}")
            try:
                topn_path = getattr(config, 'PREDICTIONS_TOPN_PATH', os.path.join(output_folder, 'predictions_top_n_scores.csv'))
                top_n_scores_df.to_csv(topn_path, encoding='utf-8-sig')
                logging.info(f"TopN 預測已保存至: {topn_path}")
            except Exception as e: logging.warning(f"保存 TopN 失敗: {e}")

            # --- 7. 評估 ---
            evaluation_results = evaluate_classification_model(
                y_test_scores, # True scores as strings 'H-A'
                top_n_scores_df, # DataFrame with Score1, Prob1, ...
                all_score_probs_df, # DataFrame with probs for all scores
                score_labels # List of all possible score strings
            )

        except Exception as e_prob:
             logging.error(f"生成概率或 TopN 預測時出錯: {e_prob}")
             import traceback; traceback.print_exc()


    final_model_package = {'FTHG_model': best_model_fthg, 'FTAG_model': best_model_ftag}
    return final_model_package, evaluation_results, all_score_probs_df, top_n_scores_df

# --- 測試代碼 ---
if __name__ == '__main__':
     # Example of how to run (assuming data_featured is loaded)
     # try:
     #     data_featured = pd.read_csv(config.DATA_WITH_FEATURES_PATH)
     #     # Assume 'features' list is loaded or defined
     #     # features = joblib.load(os.path.join(config.OUTPUT_FOLDER, 'features.joblib')) # Load if previously saved
     #     features = [col for col in data_featured.columns if col not in config.TARGET_COLS + ['Date','HomeTeam','AwayTeam','FTR','HTR','MatchID','source_file']] # Example: Use all non-target/ID cols
     #
     #     model_pkg, eval_res, probs, topn = train_evaluate_optimize_model(
     #           data_featured, features,
     #           model_type=config.MODEL_TYPE,
     #           optimize=(config.MODEL_TYPE == config.MODEL_TO_OPTIMIZE),
     #           apply_balancing=config.APPLY_DATA_BALANCING,
     #           balancing_method=config.BALANCING_METHOD
     #     )
     #     if eval_res:
     #          print("\nEvaluation Results:")
     #          for metric, value in eval_res.items():
     #               print(f"  {metric}: {value:.4f}")
     # except FileNotFoundError:
     #     print(f"Error: {config.DATA_WITH_FEATURES_PATH} not found. Run previous steps.")
     # except Exception as e:
     #     print(f"An error occurred: {e}")
     pass