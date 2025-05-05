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

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.frame")
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.series")

# --- Configuration ---
try:
    import config
    OUTPUT_FOLDER = config.OUTPUT_FOLDER
    MODEL_BASE_NAME = config.MODEL_TO_OPTIMIZE.replace('_classifier','') # Model to use for validation
    OPTIMIZED = True # Should we use the optimized version of the model?
    DATA_WITH_FEATURES_PATH = config.DATA_WITH_FEATURES_PATH # Needed for historical lookups
    VALIDATION_START_DATE = config.VALIDATION_START_DATE
    ODDS_AVAILABLE_PREMATCH = config.ODDS_AVAILABLE_PREMATCH
    CLASSIFICATION_MAX_GOALS = config.CLASSIFICATION_MAX_GOALS
    TOP_N_SCORES = config.TOP_N_SCORES
    CORRECT_1_1_PROB_FACTOR = config.CORRECT_1_1_PROB_FACTOR
    TARGET_COLS = config.TARGET_COLS
    VALIDATION_RESULTS_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_results_final.csv")
    VALIDATION_SUMMARY_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_summary_final.txt")
    # *** Path for the potentially selected features list ***
    SELECTED_FEATURES_FILENAME = f'{MODEL_BASE_NAME}_features_selected.joblib'
    SELECTED_FEATURES_PATH = os.path.join(OUTPUT_FOLDER, SELECTED_FEATURES_FILENAME)
    # Path for the full features list (fallback)
    FULL_FEATURES_FILENAME = f'{MODEL_BASE_NAME}_features.joblib'
    FULL_FEATURES_PATH = os.path.join(OUTPUT_FOLDER, FULL_FEATURES_FILENAME)

except ImportError: logging.error("無法導入 config.py。"); exit()
except AttributeError as e: logging.error(f"Config.py 缺少必要屬性: {e}"); exit()

# --- Import Functions ---
try:
    from predict_future import simulate_features_for_prediction, predict_proba_and_top_n, load_historical_data
    from model_trainer import evaluate_classification_model # Use the same eval function
    # Adjusted asset loading function is now internal to this script
except ImportError as e: logging.error(f"無法導入必需的函數: {e}"); exit()

NUM_CLASSES = CLASSIFICATION_MAX_GOALS + 1
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Adjusted Asset Loader ---
def load_assets_for_validation(model_base_name, output_folder, optimized=True):
    """Loads model and potentially selected features for validation."""
    model_pkg = {}
    features = None
    selected_features_loaded = False

    # Load Model
    model_file_suffix = "_opt" if optimized else "_base"
    logging.info(f"嘗試加載模型 '{model_base_name}' (後綴: {model_file_suffix})...")
    model_fthg_path = os.path.join(output_folder, f'{model_base_name}_FTHG{model_file_suffix}_model.joblib')
    model_ftag_path = os.path.join(output_folder, f'{model_base_name}_FTAG{model_file_suffix}_model.joblib')
    try:
        model_pkg['FTHG_model'] = joblib.load(model_fthg_path)
        model_pkg['FTAG_model'] = joblib.load(model_ftag_path)
        logging.info("模型加載成功。")
    except FileNotFoundError:
        logging.error(f"模型文件未找到: {model_fthg_path} 或 {model_ftag_path}")
        return None, None
    except Exception as e:
        logging.error(f"加載模型時出錯: {e}")
        return None, None

    # Load Features (Try selected first, then fall back to full)
    selected_features_path = os.path.join(output_folder, f'{model_base_name}_features_selected.joblib')
    full_features_path = os.path.join(output_folder, f'{model_base_name}_features.joblib')

    if os.path.exists(selected_features_path):
        try:
            features = joblib.load(selected_features_path)
            selected_features_loaded = True
            logging.info(f"成功加載篩選後的特徵列表 ({len(features)} 個) from: {selected_features_path}")
        except Exception as e:
            logging.warning(f"加載篩選後特徵列表失敗: {e}. 將嘗試加載完整列表。")
            features = None # Ensure fallback

    if features is None: # If selected list wasn't loaded or didn't exist
        if os.path.exists(full_features_path):
            try:
                features = joblib.load(full_features_path)
                logging.info(f"成功加載完整特徵列表 ({len(features)} 個) from: {full_features_path}")
            except Exception as e:
                logging.error(f"加載完整特徵列表也失敗: {e}")
                return None, None # Critical failure if no features can be loaded
        else:
            logging.error(f"特徵文件未找到: {full_features_path} (也沒有找到篩選後的文件)")
            return None, None

    return model_pkg, features


# --- Main Validation Flow ---
if __name__ == "__main__":
    logging.info("--- 啟動未來場景驗證流程 ---")

    # 1. Load Assets (Model, Features List, Historical Data)
    logging.info(f"加載模型 '{MODEL_BASE_NAME}' (Optimized: {OPTIMIZED}) 及特徵列表...")
    # *** Use the new asset loader ***
    model_package, features_to_use, = load_assets_for_validation(MODEL_BASE_NAME, OUTPUT_FOLDER, optimized=OPTIMIZED)

    logging.info(f"加載包含特徵的歷史數據從: {DATA_WITH_FEATURES_PATH}")
    historical_data_full = load_historical_data(DATA_WITH_FEATURES_PATH)

    if not model_package or not features_to_use or historical_data_full is None:
        logging.error("加載模型、特徵或歷史數據失敗，驗證中止。")
        exit()

    model_fthg = model_package.get('FTHG_model'); model_ftag = model_package.get('FTAG_model')
    if not model_fthg or not model_ftag:
        logging.error("加載的模型包不完整 (缺少 FTHG 或 FTAG 模型)。")
        exit()

    logging.info(f"模型和 {len(features_to_use)} 個特徵已加載。")
    logging.info(f"完整歷史數據維度: {historical_data_full.shape}")


    # 2. Filter Validation Set
    # (Code identical to previous version)
    logging.info(f"篩選日期 >= {VALIDATION_START_DATE} 的比賽作為驗證集...")
    try:
        validation_start_dt = pd.to_datetime(VALIDATION_START_DATE)
        if not pd.api.types.is_datetime64_any_dtype(historical_data_full['Date']):
            historical_data_full['Date'] = pd.to_datetime(historical_data_full['Date'], errors='coerce')
            historical_data_full.dropna(subset=['Date'], inplace=True)
        validation_df_raw = historical_data_full[historical_data_full['Date'] >= validation_start_dt].copy()
    except Exception as e: logging.error(f"篩選驗證集時出錯: {e}"); exit()
    if validation_df_raw.empty: logging.error(f"未找到日期 >= {VALIDATION_START_DATE} 的比賽。"); exit()
    logging.info(f"找到 {len(validation_df_raw)} 場比賽用於驗證。")
    required_val_cols = ['HomeTeam', 'AwayTeam', 'Date', 'FTHG', 'FTAG'] + ODDS_AVAILABLE_PREMATCH
    missing_val_cols = [c for c in required_val_cols if c not in validation_df_raw.columns]
    if missing_val_cols: logging.error(f"驗證集缺少必要列: {missing_val_cols}"); exit()


    # 3. Simulate Pre-Match Features for Validation Set
    logging.info(f"為驗證集模擬賽前特徵 (使用 {len(features_to_use)} 個特徵)...")
    validation_features_list = []; validation_indices = []
    historical_data_for_simulation = historical_data_full[historical_data_full['Date'] < validation_start_dt].copy()
    if historical_data_for_simulation.empty:
         logging.warning(f"用於模擬的歷史數據為空 (Date < {VALIDATION_START_DATE})。")

    sim_success_count = 0; sim_fail_count = 0; skip_missing_odds_count = 0
    for index, row in tqdm(validation_df_raw.iterrows(), total=len(validation_df_raw), desc="Simulating Features"):
        home_team = row['HomeTeam']; away_team = row['AwayTeam']
        match_date = row['Date']; match_date_str = match_date.strftime('%Y-%m-%d')
        prematch_odds = {}; missing_critical_odds = False
        for odd_col in ODDS_AVAILABLE_PREMATCH:
            if odd_col in row and pd.notna(row[odd_col]) and row[odd_col] > 0:
                prematch_odds[odd_col] = row[odd_col]
            else:
                prematch_odds[odd_col] = np.nan
                if odd_col in ['B365D', 'B365A'] and not getattr(config, 'FILL_PROB_WITH_DEFAULT', False):
                    missing_critical_odds = True
        if missing_critical_odds: skip_missing_odds_count += 1; continue

        # *** Pass the loaded features_to_use list ***
        simulated_features = simulate_features_for_prediction(
            home_team, away_team, match_date, prematch_odds,
            historical_data_for_simulation,
            features_to_use # Use the list loaded earlier
        )

        if simulated_features is not None:
            validation_features_list.append(simulated_features); validation_indices.append(index)
            sim_success_count += 1
        else:
            sim_fail_count += 1
            logging.warning(f"無法為比賽索引 {index} ({match_date_str}) 模擬特徵。")

    logging.info(f"特徵模擬完成。成功: {sim_success_count}, 失敗: {sim_fail_count}, 因賠率跳過: {skip_missing_odds_count}")
    if not validation_features_list: logging.error("未能為任何驗證比賽模擬特徵。"); exit()
    validation_features_df = pd.DataFrame(validation_features_list, index=validation_indices)
    logging.info(f"模擬特徵 DataFrame 維度: {validation_features_df.shape}")
    # Optional: Save simulated features (using the active feature set)
    # validation_features_df.to_csv(VALIDATION_FEATURES_PATH, index=True, encoding='utf-8-sig')
    if validation_features_df.isnull().any().any():
        logging.warning("模擬特徵中發現 NaN 值！嘗試用 0 填充...");
        validation_features_df = validation_features_df.fillna(0)


    # 4. Execute Predictions on Simulated Features
    logging.info("在模擬的驗證特徵上執行預測...")
    all_probs_list = []; top_n_list = []
    pred_success_count = 0; pred_fail_count = 0
    # Ensure columns match the required features exactly
    validation_features_df = validation_features_df[features_to_use]

    for idx in tqdm(validation_features_df.index, desc="Predicting"):
        features_row = validation_features_df.loc[idx]
        probs_s, top_n_s = predict_proba_and_top_n(model_package, features_row)
        if probs_s is not None and top_n_s is not None:
            all_probs_list.append(probs_s.rename(idx))
            top_n_row_data = {}
            scores_probs = list(top_n_s.items())
            for i in range(TOP_N_SCORES):
                 if i < len(scores_probs): top_n_row_data[f'Score{i+1}'], top_n_row_data[f'Prob{i+1}'] = scores_probs[i]
                 else: top_n_row_data[f'Score{i+1}'], top_n_row_data[f'Prob{i+1}'] = np.nan, np.nan
            top_n_list.append(pd.Series(top_n_row_data, name=idx))
            pred_success_count += 1
        else:
            pred_fail_count += 1; logging.warning(f"預測失敗 for index {idx}.")

    logging.info(f"預測完成。成功: {pred_success_count}, 失敗: {pred_fail_count}")
    if not all_probs_list or not top_n_list: logging.error("未能生成任何驗證預測。"); exit()
    all_probs_val = pd.concat(all_probs_list, axis=1).T
    top_n_val = pd.concat(top_n_list, axis=1).T
    logging.info(f"合併後 All Probabilities DF shape: {all_probs_val.shape}")
    logging.info(f"合併後 Top N DF shape: {top_n_val.shape}")


    # 5. Evaluate Predictions
    # (Code identical to previous version)
    logging.info("評估驗證結果...")
    y_true_val = validation_df_raw.loc[validation_indices]
    y_true_val_scores = y_true_val['FTHG'].astype(int).astype(str) + '-' + y_true_val['FTAG'].astype(int).astype(str)
    possible_scores = list(product(range(NUM_CLASSES), range(NUM_CLASSES)))
    score_labels = [f"{i}-{j}" for i, j in possible_scores]
    validation_eval_results = evaluate_classification_model(y_true_val_scores, top_n_val, all_probs_val, score_labels)


    # 6. Save Results and Summary
    # (Code identical to previous version, but summary indicates feature count)
    logging.info("--- 未來場景驗證評估結果 ---")
    if validation_eval_results:
        for metric, value in validation_eval_results.items(): logging.info(f"  {metric}: {value:.4f}")
    else: logging.warning("未能計算驗證評估結果。")
    logging.info("保存驗證結果...")
    validation_output_df = validation_df_raw.loc[validation_indices, ['Date','HomeTeam','AwayTeam','FTHG','FTAG']].copy()
    validation_output_df['ActualScore'] = y_true_val_scores
    validation_output_df = pd.merge(validation_output_df, top_n_val, left_index=True, right_index=True, how='left')
    try:
        validation_output_df.to_csv(VALIDATION_RESULTS_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"驗證結果已保存至: {VALIDATION_RESULTS_PATH}")
    except Exception as e: logging.error(f"保存驗證結果失敗: {e}")
    try:
        with open(VALIDATION_SUMMARY_PATH, 'w', encoding='utf-8') as f:
            f.write("===== 未來場景驗證摘要 =====\n")
            f.write(f"驗證日期: >= {VALIDATION_START_DATE}\n")
            f.write(f"總比賽數 (在日期範圍內): {len(validation_df_raw)}\n")
            f.write(f"成功模擬特徵數: {sim_success_count}\n")
            f.write(f"成功預測數 (用於評估): {pred_success_count}\n")
            f.write(f"模型: {MODEL_BASE_NAME} (Optimized: {OPTIMIZED})\n")
            # *** Indicate which feature set was used ***
            features_path_used = SELECTED_FEATURES_PATH if os.path.exists(SELECTED_FEATURES_PATH) else FULL_FEATURES_PATH
            f.write(f"使用特徵數: {len(features_to_use)} (來自: {'Selected' if os.path.exists(SELECTED_FEATURES_PATH) else 'Full'})\n")
            f.write(f"賽前可用賠率列: {ODDS_AVAILABLE_PREMATCH}\n")
            f.write("\n--- 評估指標 ---\n")
            if validation_eval_results:
                for metric, value in validation_eval_results.items(): f.write(f"  {metric}: {value:.4f}\n")
            else: f.write("  未能生成評估指標。\n")
        logging.info(f"驗證摘要已保存至: {VALIDATION_SUMMARY_PATH}")
    except Exception as e: logging.error(f"保存驗證摘要失敗: {e}")

    logging.info("--- 未來場景驗證流程執行完畢 ---")