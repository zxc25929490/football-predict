# validate_on_future_like.py
import pandas as pd
import numpy as np
import joblib
import os
import logging
from itertools import product
from sklearn.metrics import accuracy_score, log_loss # Import necessary metrics
from tqdm import tqdm
import warnings

# Ignore specific FutureWarning from pandas
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.frame")
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.series")

# --- Configuration ---
try:
    import config
    OUTPUT_FOLDER = config.OUTPUT_FOLDER
    # Determine model name and if optimized version should be loaded
    MODEL_BASE_NAME = config.MODEL_TO_OPTIMIZE.replace('_classifier','')
    OPTIMIZED = True # Assume we want to validate the optimized model if it exists
    DATA_WITH_FEATURES_PATH = config.DATA_WITH_FEATURES_PATH # Path to the data used for training (needed for historical lookups)
    VALIDATION_START_DATE = config.VALIDATION_START_DATE
    ODDS_AVAILABLE_PREMATCH = config.ODDS_AVAILABLE_PREMATCH # Odds columns assumed available before the match
    CLASSIFICATION_MAX_GOALS = config.CLASSIFICATION_MAX_GOALS
    TOP_N_SCORES = config.TOP_N_SCORES
    CORRECT_1_1_PROB_FACTOR = config.CORRECT_1_1_PROB_FACTOR
    TARGET_COLS = config.TARGET_COLS
    # Output paths for validation results
    VALIDATION_FEATURES_PATH = os.path.join(OUTPUT_FOLDER, "validation_simulated_features_final.csv")
    VALIDATION_RESULTS_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_results_final.csv")
    VALIDATION_SUMMARY_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_summary_final.txt")
except ImportError: logging.error("無法導入 config.py。"); exit()
except AttributeError as e: logging.error(f"Config.py 缺少必要屬性: {e}"); exit()


# --- Import Functions ---
try:
    # Functions needed from predict_future module
    from predict_future import load_prediction_assets, simulate_features_for_prediction, predict_proba_and_top_n, load_historical_data
    # Function needed from model_trainer for evaluation consistency
    from model_trainer import evaluate_classification_model # Use the same eval function
except ImportError as e: logging.error(f"無法導入必需的函數: {e}"); exit()

NUM_CLASSES = CLASSIFICATION_MAX_GOALS + 1
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Main Validation Flow ---
if __name__ == "__main__":
    logging.info("--- 啟動未來場景驗證流程 ---")

    # 1. Load Assets (Model, Features List, Historical Data)
    logging.info(f"加載模型 '{MODEL_BASE_NAME}' (Optimized: {OPTIMIZED}) 及特徵列表...")
    model_package, features_trained, _ = load_prediction_assets(MODEL_BASE_NAME, OUTPUT_FOLDER, optimized=OPTIMIZED)

    logging.info(f"加載包含特徵的歷史數據從: {DATA_WITH_FEATURES_PATH}")
    # Use the *original* data source that contained features and all matches for historical simulation
    # This assumes DATA_WITH_FEATURES_PATH points to the output of feature_generator
    historical_data_full = load_historical_data(DATA_WITH_FEATURES_PATH)

    if not model_package or not features_trained or historical_data_full is None:
        logging.error("加載模型、特徵或歷史數據失敗，驗證中止。")
        exit()

    model_fthg = model_package.get('FTHG_model'); model_ftag = model_package.get('FTAG_model')
    if not model_fthg or not model_ftag:
        logging.error("加載的模型包不完整 (缺少 FTHG 或 FTAG 模型)。")
        exit()

    logging.info(f"模型和 {len(features_trained)} 個特徵已加載。")
    logging.info(f"完整歷史數據維度: {historical_data_full.shape}")


    # 2. Filter Validation Set
    logging.info(f"篩選日期 >= {VALIDATION_START_DATE} 的比賽作為驗證集...")
    try:
        validation_start_dt = pd.to_datetime(VALIDATION_START_DATE)
        # Ensure 'Date' column is datetime type in historical_data_full
        if not pd.api.types.is_datetime64_any_dtype(historical_data_full['Date']):
            historical_data_full['Date'] = pd.to_datetime(historical_data_full['Date'], errors='coerce')
            historical_data_full.dropna(subset=['Date'], inplace=True) # Drop conversion failures

        validation_df_raw = historical_data_full[historical_data_full['Date'] >= validation_start_dt].copy()
    except Exception as e:
        logging.error(f"篩選驗證集時出錯: {e}")
        exit()

    if validation_df_raw.empty:
        logging.error(f"在 {DATA_WITH_FEATURES_PATH} 中未找到日期 >= {VALIDATION_START_DATE} 的比賽。")
        exit()
    logging.info(f"找到 {len(validation_df_raw)} 場比賽用於驗證。")

    # Ensure necessary columns exist in validation_df_raw
    required_val_cols = ['HomeTeam', 'AwayTeam', 'Date', 'FTHG', 'FTAG'] + ODDS_AVAILABLE_PREMATCH
    missing_val_cols = [c for c in required_val_cols if c not in validation_df_raw.columns]
    if missing_val_cols:
        logging.error(f"驗證集缺少必要列: {missing_val_cols}")
        exit()


    # 3. Simulate Pre-Match Features for Validation Set
    logging.info("為驗證集模擬賽前特徵...")
    validation_features_list = []; validation_indices = []
    # Historical data for simulation = data *before* the validation start date
    historical_data_for_simulation = historical_data_full[historical_data_full['Date'] < validation_start_dt].copy()
    if historical_data_for_simulation.empty:
         logging.warning(f"用於模擬的歷史數據為空 (Date < {VALIDATION_START_DATE})。特徵可能基於全局默認值。")


    sim_success_count = 0
    sim_fail_count = 0
    skip_missing_odds_count = 0

    for index, row in tqdm(validation_df_raw.iterrows(), total=len(validation_df_raw), desc="Simulating Features"):
        home_team = row['HomeTeam']
        away_team = row['AwayTeam']
        match_date = row['Date'] # Already datetime object
        match_date_str = match_date.strftime('%Y-%m-%d') # For logging

        # Prepare pre-match odds dictionary
        prematch_odds = {}
        odds_found_log = {}
        missing_critical_odds = False
        for odd_col in ODDS_AVAILABLE_PREMATCH:
            if odd_col in row and pd.notna(row[odd_col]) and row[odd_col] > 0: # Ensure odds > 0
                prematch_odds[odd_col] = row[odd_col]
                odds_found_log[odd_col] = row[odd_col]
            else:
                prematch_odds[odd_col] = np.nan # Ensure key exists but is NaN
                # Check if critical B365 odds are missing (needed for simulate_features logic)
                if odd_col in ['B365D', 'B365A']:
                     # If default filling is disabled, missing these is critical
                     if not getattr(config, 'FILL_PROB_WITH_DEFAULT', False):
                         missing_critical_odds = True
                         logging.debug(f"跳過比賽 {index} ({match_date_str}): 缺少關鍵賠率 {odd_col} 且不允許默認填充。")

        # logging.debug(f"Match {index} ({match_date_str}): Prematch Odds: {odds_found_log}")
        if missing_critical_odds:
             skip_missing_odds_count += 1
             continue # Skip this match

        # Call the simulation function from predict_future
        simulated_features = simulate_features_for_prediction(
            home_team=home_team,
            away_team=away_team,
            match_date=match_date, # Pass datetime object
            odds=prematch_odds,
            historical_df=historical_data_for_simulation, # Pass the *past* data
            features_list=features_trained # The list of features the model expects
        )

        if simulated_features is not None:
            validation_features_list.append(simulated_features)
            validation_indices.append(index) # Keep track of the original index
            sim_success_count += 1
        else:
            sim_fail_count += 1
            logging.warning(f"無法為比賽索引 {index} ({home_team} vs {away_team}, {match_date_str}) 模擬特徵。")

    logging.info(f"特徵模擬完成。成功: {sim_success_count}, 失敗: {sim_fail_count}, 因賠率跳過: {skip_missing_odds_count}")

    if not validation_features_list:
        logging.error("未能為任何驗證比賽模擬特徵。驗證中止。")
        exit()

    # Create DataFrame from simulated features
    validation_features_df = pd.DataFrame(validation_features_list, index=validation_indices)
    logging.info(f"模擬特徵 DataFrame 維度: {validation_features_df.shape}")

    # Save simulated features (optional but useful for debugging)
    try:
         validation_features_df.to_csv(VALIDATION_FEATURES_PATH, index=True, encoding='utf-8-sig')
         logging.info(f"模擬的驗證特徵已保存至: {VALIDATION_FEATURES_PATH}")
    except Exception as e_save_feat:
         logging.warning(f"保存模擬特徵失敗: {e_save_feat}")

    # Check for NaNs in simulated features (should have been handled by simulation function, but double-check)
    if validation_features_df.isnull().any().any():
        logging.warning("模擬特徵中發現 NaN 值！這不應該發生。嘗試用 0 填充...")
        nan_cols = validation_features_df.columns[validation_features_df.isnull().any()].tolist()
        logging.warning(f"含 NaN 的列: {nan_cols}")
        validation_features_df = validation_features_df.fillna(0) # Last resort fill


    # 4. Execute Predictions on Simulated Features
    logging.info("在模擬的驗證特徵上執行預測...")
    all_probs_list = []; top_n_list = []
    pred_success_count = 0; pred_fail_count = 0

    # Predict row by row using the loaded model package
    # Ensure validation_features_df columns are in the same order as features_trained if needed
    validation_features_df = validation_features_df[features_trained] # Reorder columns to match training

    for idx in tqdm(validation_features_df.index, desc="Predicting"):
        features_row = validation_features_df.loc[idx] # Get the row of simulated features
        probs_s, top_n_s = predict_proba_and_top_n(model_package, features_row) # Pass the Series

        if probs_s is not None and top_n_s is not None:
            all_probs_list.append(probs_s.rename(idx)) # Rename Series index to match original index
            # Convert Top N Series (index=score, value=prob) to a row for the DataFrame
            top_n_row_data = {}
            scores_probs = list(top_n_s.items())
            for i in range(TOP_N_SCORES):
                 if i < len(scores_probs):
                      score, prob = scores_probs[i]
                      top_n_row_data[f'Score{i+1}'] = score
                      top_n_row_data[f'Prob{i+1}'] = prob
                 else: # Handle cases where model predicts fewer than N top scores (unlikely but possible)
                      top_n_row_data[f'Score{i+1}'] = np.nan
                      top_n_row_data[f'Prob{i+1}'] = np.nan
            top_n_list.append(pd.Series(top_n_row_data, name=idx))
            pred_success_count += 1
        else:
            pred_fail_count += 1
            logging.warning(f"預測失敗 for index {idx}.")

    logging.info(f"預測完成。成功: {pred_success_count}, 失敗: {pred_fail_count}")

    if not all_probs_list or not top_n_list:
        logging.error("未能生成任何驗證預測。驗證中止。")
        exit()

    # Combine results into DataFrames
    all_probs_val = pd.concat(all_probs_list, axis=1).T # Transpose to get rows=matches, cols=scores
    top_n_val = pd.concat(top_n_list, axis=1).T
    logging.info(f"合併後 All Probabilities DF shape: {all_probs_val.shape}")
    logging.info(f"合併後 Top N DF shape: {top_n_val.shape}")


    # 5. Evaluate Predictions
    logging.info("評估驗證結果...")
    # Get true scores from the original validation dataframe, aligned by index
    y_true_val = validation_df_raw.loc[validation_indices] # Use the indices for which prediction was successful
    y_true_val_scores = y_true_val['FTHG'].astype(int).astype(str) + '-' + y_true_val['FTAG'].astype(int).astype(str)

    # Define all possible score labels for evaluation
    possible_scores = list(product(range(NUM_CLASSES), range(NUM_CLASSES)))
    score_labels = [f"{i}-{j}" for i, j in possible_scores]

    # Call the evaluation function (imported from model_trainer)
    validation_eval_results = evaluate_classification_model(
        y_true_scores=y_true_val_scores,
        y_pred_top_n=top_n_val,
        y_pred_probs_df=all_probs_val,
        labels=score_labels
        )


    # 6. Save Results and Summary
    logging.info("--- 未來場景驗證評估結果 ---")
    if validation_eval_results:
        for metric, value in validation_eval_results.items():
             logging.info(f"  {metric}: {value:.4f}")
    else:
        logging.warning("未能計算驗證評估結果。")

    logging.info("保存驗證結果...")
    # Create output DataFrame with actuals and predictions
    validation_output_df = validation_df_raw.loc[validation_indices, ['Date','HomeTeam','AwayTeam','FTHG','FTAG']].copy()
    validation_output_df['ActualScore'] = y_true_val_scores
    # Merge with Top N predictions
    validation_output_df = pd.merge(validation_output_df, top_n_val, left_index=True, right_index=True, how='left')

    try:
        validation_output_df.to_csv(VALIDATION_RESULTS_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"驗證結果已保存至: {VALIDATION_RESULTS_PATH}")
    except Exception as e: logging.error(f"保存驗證結果失敗: {e}")

    # Save summary file
    try:
        with open(VALIDATION_SUMMARY_PATH, 'w', encoding='utf-8') as f:
            f.write("===== 未來場景驗證摘要 =====\n")
            f.write(f"驗證日期: >= {VALIDATION_START_DATE}\n")
            f.write(f"總比賽數: {len(validation_df_raw)}\n")
            f.write(f"成功模擬特徵數: {sim_success_count}\n")
            f.write(f"成功預測數 (用於評估): {pred_success_count}\n")
            f.write(f"模型: {MODEL_BASE_NAME} (Optimized: {OPTIMIZED})\n")
            f.write(f"特徵數: {len(features_trained)}\n")
            f.write(f"賽前可用賠率列: {ODDS_AVAILABLE_PREMATCH}\n")
            f.write("\n--- 評估指標 ---\n")
            if validation_eval_results:
                for metric, value in validation_eval_results.items():
                     f.write(f"  {metric}: {value:.4f}\n")
            else:
                f.write("  未能生成評估指標。\n")
        logging.info(f"驗證摘要已保存至: {VALIDATION_SUMMARY_PATH}")
    except Exception as e: logging.error(f"保存驗證摘要失敗: {e}")

    logging.info("--- 未來場景驗證流程執行完畢 ---")