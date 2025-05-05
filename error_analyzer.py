# error_analyzer.py
import pandas as pd
import numpy as np
import joblib
import os
import logging
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

try: import config
except ModuleNotFoundError: exit("錯誤：無法找到 config.py。")
try: from model_trainer import time_based_split # 只導入 time_split
except ImportError: exit("錯誤：無法導入 model_trainer。")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

ERROR_ANALYSIS_OUTPUT_FILE_TPL = os.path.join(config.OUTPUT_FOLDER, "{model_name}_error_analysis_detail.csv") # 更名
CONFUSION_MATRIX_OUTPUT_FILE_TPL = os.path.join(config.OUTPUT_FOLDER, "{model_name}_confusion_matrix.png")

# *** Add 'features_path_override=None' to the function signature ***
def load_model_and_features(model_base_name, output_folder, optimized=True, features_path_override=None):
    """Loads model and features, allowing override for the features path."""
    logging.info(f"Loading assets for error analysis: {model_base_name} (Optimized: {optimized})")
    model_file_suffix = "_opt" if optimized else "_base"

    # --- Load Model ---
    model_fthg_path = os.path.join(output_folder, f'{model_base_name}_FTHG{model_file_suffix}_model.joblib')
    model_ftag_path = os.path.join(output_folder, f'{model_base_name}_FTAG{model_file_suffix}_model.joblib')
    model_pkg = {}
    try:
        model_pkg['FTHG_model'] = joblib.load(model_fthg_path)
        model_pkg['FTAG_model'] = joblib.load(model_ftag_path)
        logging.info("Models loaded successfully for analysis.")
    except FileNotFoundError:
        logging.error(f"Error analysis: Model files not found ({model_fthg_path} or {model_ftag_path})")
        return None, None
    except Exception as e:
        logging.error(f"Error analysis: Error loading models: {e}")
        return None, None

    # --- Load Features ---
    features = None
    # *** Use the override path if provided and exists ***
    if features_path_override and os.path.exists(features_path_override):
        features_path_to_load = features_path_override
        logging.info(f"Using provided features path override: {features_path_to_load}")
    else:
        # *** Otherwise, use the default path ***
        features_path_to_load = os.path.join(output_folder, f'{model_base_name}_features.joblib')
        if features_path_override:
             logging.warning(f"Provided features path override '{features_path_override}' not found. Using default: {features_path_to_load}")

    if os.path.exists(features_path_to_load):
        try:
            features = joblib.load(features_path_to_load)
            logging.info(f"Features loaded successfully from: {features_path_to_load} ({len(features)} features)")
        except Exception as e:
            logging.error(f"Error analysis: Error loading features from {features_path_to_load}: {e}")
            return None, None # Cannot proceed without features
    else:
         logging.error(f"Error analysis: Features file not found at {features_path_to_load}")
         return None, None # Cannot proceed without features

    return model_pkg, features
def analyze_errors(model_pkg, features, data_subset_for_analysis, model_name):
    """執行錯誤分析 (適用於多分類模型)"""
    logging.info(f"--- 開始對模型 '{model_name}' 進行錯誤分析 ---")
    target_cols=config.TARGET_COLS; test_split_date=config.TEST_SPLIT_DATE
    max_goals = config.CLASSIFICATION_MAX_GOALS; num_classes = max_goals + 1

    # 1. 數據分割
    try:
        if 'Date' not in data_subset_for_analysis.columns: raise ValueError("缺少 'Date' 列")
        _, test_df = time_based_split(data_subset_for_analysis, date_col='Date', split_date=test_split_date)
        logging.info(f"測試集維度用於錯誤分析: {test_df.shape}")
        if not all(f in test_df.columns for f in features): raise ValueError(f"測試數據缺少特徵")
        X_test = test_df[features]; info_cols_present = [col for col in ['Date','HomeTeam','AwayTeam']+target_cols if col in test_df.columns]; y_test = test_df[info_cols_present]
    except Exception as e: logging.error(f"數據準備/分割出錯: {e}"); return

    # 2. 生成概率和 TopN 預測
    y_pred_probs_fthg = None; y_pred_probs_ftag = None
    all_score_probs_df = None; top_n_scores_df = None
    model_fthg = model_pkg.get('FTHG_model')
    model_ftag = model_pkg.get('FTAG_model')

    if model_fthg and model_ftag:
        try:
            logging.info("在測試集上生成概率...")
            y_pred_probs_fthg = model_fthg.predict_proba(X_test)
            y_pred_probs_ftag = model_ftag.predict_proba(X_test)

            possible_scores = list(product(range(num_classes), range(num_classes)))
            score_labels = [f"{i}-{j}" for i, j in possible_scores]
            all_score_probs = np.zeros((len(X_test), len(possible_scores)))

            for idx, (hg_probs, ag_probs) in enumerate(zip(y_pred_probs_fthg, y_pred_probs_ftag)):
                 for score_idx, (i, j) in enumerate(possible_scores):
                      p_hg = hg_probs[i] if i < max_goals else hg_probs[max_goals:].sum()
                      p_ag = ag_probs[j] if j < max_goals else ag_probs[max_goals:].sum()
                      all_score_probs[idx, score_idx] = p_hg * p_ag

            all_score_probs_df = pd.DataFrame(all_score_probs, index=X_test.index, columns=score_labels)

            # 校正 1-1
            if '1-1' in all_score_probs_df.columns and config.CORRECT_1_1_PROB_FACTOR < 1.0:
                all_score_probs_df['1-1'] *= config.CORRECT_1_1_PROB_FACTOR
                row_sums_corrected = all_score_probs_df.sum(axis=1)
                # 避免除零
                all_score_probs_df = all_score_probs_df.div(row_sums_corrected.squeeze().replace(0, 1), axis=0)

            # 生成 TopN
            top_n = config.TOP_N_SCORES
            top_n_indices = np.argsort(-all_score_probs_df.values, axis=1)[:, :top_n]
            top_n_scores = np.array(score_labels)[top_n_indices]
            top_n_probs = np.sort(-all_score_probs_df.values, axis=1)[:, :top_n] * -1
            top_n_data = {}
            for i in range(top_n): top_n_data[f'Score{i+1}']=top_n_scores[:,i]; top_n_data[f'Prob{i+1}']=top_n_probs[:,i]
            top_n_scores_df = pd.DataFrame(top_n_data, index=X_test.index)
            logging.info("概率和 TopN 預測生成完成。")

        except Exception as e_prob: logging.error(f"生成概率或 TopN 出錯: {e_prob}"); return
    else: logging.error("缺少 FTHG 或 FTAG 模型組件。"); return

    # 3. 合併結果
    results_df = y_test.copy() # 從包含真實目標和 ID 的 y_test 開始
    results_df['ActualScore'] = results_df[target_cols[0]].astype(int).astype(str) + '-' + results_df[target_cols[1]].astype(int).astype(str)
    # 合併 TopN 預測
    results_df = pd.merge(results_df, top_n_scores_df, left_index=True, right_index=True, how='left')
    results_df['PredictedScore_Top1'] = results_df['Score1'] # Top 1 作為主要預測

    # 4. 識別錯誤 (基於 Top 1)
    results_df['IsCorrect_Top1'] = (results_df['ActualScore'] == results_df['PredictedScore_Top1'])
    errors_df = results_df[~results_df['IsCorrect_Top1']].copy()
    num_errors = len(errors_df); total_predictions = len(results_df)
    accuracy = 1 - (num_errors / total_predictions) if total_predictions > 0 else 0
    logging.info(f"共 {total_predictions} 場，Top 1 預測錯誤 {num_errors} 場，準確率: {accuracy:.4f}")
    if errors_df.empty: logging.info("模型 Top 1 預測無錯誤！"); return

    # 5. 錯誤分析 (基於 Top 1)
    logging.info("--- 開始具體錯誤分析 (基於 Top 1) ---")
    error_counts_actual = errors_df['ActualScore'].value_counts().reset_index(); error_counts_actual.columns=['ActualScore','ErrorCount']; logging.info("\n錯誤的實際比分 (Top 10):\n"+error_counts_actual.head(10).to_string())
    error_counts_pred = errors_df['PredictedScore_Top1'].value_counts().reset_index(); error_counts_pred.columns=['PredictedScore_Top1','ErrorCount']; logging.info("\n錯誤的預測比分 (Top 10):\n"+error_counts_pred.head(10).to_string())
    common_errors = errors_df.groupby(['ActualScore', 'PredictedScore_Top1']).size().reset_index(name='Count').sort_values('Count', ascending=False); logging.info("\n最常見錯誤轉換 (Top 10):\n"+common_errors.head(10).to_string())

    # 計算 TopN 覆蓋率等其他指標可以在 evaluate_classification_model 中完成
    # 這裡主要保存詳細錯誤信息

    # 6. 保存包含特徵的詳細錯誤報告
    try:
        # 合併特徵數據
        error_detail_df = pd.merge(errors_df, test_df[features], left_index=True, right_index=True, how='left')
        error_filename = ERROR_ANALYSIS_OUTPUT_FILE_TPL.format(model_name=model_name)
        error_detail_df.to_csv(error_filename, index=False, encoding='utf-8-sig')
        logging.info(f"詳細錯誤分析結果 (含特徵) 已保存: {error_filename}")
    except Exception as e_save: logging.error(f"保存錯誤分析結果時出錯: {e_save}")

# --- 主程序入口 ---
if __name__ == "__main__":
     pass # 主流程在 main_pipeline.py