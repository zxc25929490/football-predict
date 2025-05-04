# main_pipeline.py
import logging
import pandas as pd
import numpy as np
import os
import config

# --- 導入模塊 ---
try: from data_quality_checker import check_and_clean_data_quality
except ImportError: logging.error("無法導入 data_quality_checker."); check_and_clean_data_quality = None
try: from feature_generator import generate_and_select_features # Now generates all features
except ImportError: logging.error("無法導入 feature_generator."); generate_and_select_features = None
try: from model_trainer import train_evaluate_optimize_model, time_based_split
except ImportError: logging.error("無法導入 model_trainer."); train_evaluate_optimize_model = None; time_based_split = None
try: from error_analyzer import analyze_errors, load_model_and_features as load_for_analysis
except ImportError: logging.error("無法導入 error_analyzer."); analyze_errors = None; load_for_analysis = None
try: import xgboost as xgb; XGBOOST_INSTALLED = True
except ImportError: XGBOOST_INSTALLED = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_full_pipeline(optimize_models=False, run_error_analysis=True):
    """執行完整的數據處理、特徵工程、質量檢查和模型訓練流程 - 最終計劃版 (無特徵篩選)"""
    logging.info(f"===== 開始完整足球預測管道 (最終計劃 - 無特徵篩選) =====")
    logging.info(f"模型優化: {'啟用' if optimize_models else '禁用'}. 錯誤分析: {'啟用' if run_error_analysis else '禁用'}")

    if not all([check_and_clean_data_quality, generate_and_select_features, train_evaluate_optimize_model]):
        logging.error("缺少必要模塊，管道中止。"); return None, None

    # === Stage 0: 加載 Lv1 清理數據 ===
    cleaned_lv1_path = getattr(config, 'CLEANED_DATA_LV1_PATH', 'cleaned_football_data_lv1.csv') # Use config path or default
    if not os.path.exists(cleaned_lv1_path):
        logging.error(f"輸入文件 '{cleaned_lv1_path}' 不存在！請確保已執行初始數據清理。")
        return None, None
    logging.info(f"--- Stage 0: 加載 '{cleaned_lv1_path}' ---")
    data_lv1 = None
    try:
        data_lv1 = pd.read_csv(cleaned_lv1_path, low_memory=False)
        logging.info(f"加載維度: {data_lv1.shape}")
    except Exception as e: logging.error(f"Stage 0 加載數據時出錯: {e}"); return None, None
    if data_lv1 is None or data_lv1.empty: logging.error("Stage 0 後數據為空！"); return None, None

    # === Stage 1: 數據質量檢查 (Plan Step 1) ===
    logging.info(f"--- Stage 1: 數據質量檢查 ---")
    data_quality_checked = None; restore_hst_ast = False # Flag from quality check
    try:
        data_quality_checked, restore_hst_ast = check_and_clean_data_quality(data_lv1.copy(), config.OUTPUT_FOLDER)
        if data_quality_checked is None or data_quality_checked.empty: raise ValueError("質量檢查後數據為空。")
        logging.info(f"質量檢查完成，數據維度: {data_quality_checked.shape}")
        if restore_hst_ast: logging.warning("觸發恢復標誌 (restore_hst_ast=True)！這將影響中等缺失值處理策略。")
        else: logging.info("未觸發恢復標誌。")
    except Exception as e: logging.error(f"Stage 1 數據質量檢查時出錯: {e}"); return None, None

    # === Stage 2: 處理中缺失值 (Plan Step 2) ===
    logging.info(f"--- Stage 2: 處理中等缺失值 ---")
    data_cleaned_final = data_quality_checked.copy()
    # Load configuration for this step
    cols_to_remove = getattr(config, 'HIGH_MISSING_ODDS_COLS_TO_REMOVE', [])
    cols_to_check_rows = getattr(config, 'MEDIUM_MISSING_COLS_FOR_ROW_REMOVAL', [])
    min_rows_threshold = getattr(config, 'MIN_ROWS_THRESHOLD_AFTER_CLEANING', 1000) # Default low threshold if not set
    core_stats_to_keep = getattr(config, 'CORE_STATS_COLS_TO_KEEP_IF_LOW_ROWS', [])
    cols_to_drop_rows_anyway = getattr(config, 'COLS_TO_DROP_ROWS_IF_LOW_ROWS', [])
    impute_later_cols = [] # Columns identified for imputation in the next stage

    # Remove high missing columns
    cols_to_remove_present = [c for c in cols_to_remove if c in data_cleaned_final.columns]
    if cols_to_remove_present:
        data_cleaned_final.drop(columns=cols_to_remove_present, inplace=True)
        logging.info(f"移除 {len(cols_to_remove_present)} 個高缺失列 (如賠率): {cols_to_remove_present}")
    logging.info(f"移除高缺失列後維度: {data_cleaned_final.shape}")

    # Decide strategy for medium missing columns
    cols_to_check_rows_present = [c for c in cols_to_check_rows if c in data_cleaned_final.columns]
    if cols_to_check_rows_present:
        rows_before_check = len(data_cleaned_final)
        # Check how many rows would remain if we drop NaNs in these columns
        rows_after_dropna = len(data_cleaned_final.dropna(subset=cols_to_check_rows_present))
        logging.info(f"檢查中等缺失列 {cols_to_check_rows_present}:")
        logging.info(f"  當前行數: {rows_before_check}")
        logging.info(f"  若移除所有含 NaN 行，預計剩餘: {rows_after_dropna}")

        # Strategy Decision: Drop rows or Impute later?
        if rows_after_dropna >= min_rows_threshold and not restore_hst_ast:
            # Strategy 1: Drop rows if enough data remains and no restore flag
            logging.info(f"執行移除缺失行策略 (因 {rows_after_dropna} >= {min_rows_threshold} 且 restore_hst_ast=False)。")
            rows_before_drop = len(data_cleaned_final)
            data_cleaned_final.dropna(subset=cols_to_check_rows_present, inplace=True)
            rows_dropped = rows_before_drop - len(data_cleaned_final)
            logging.info(f"移除了 {rows_dropped} 行在 {cols_to_check_rows_present} 中含 NaN 的數據。")
        else:
            # Strategy 2: Keep rows, identify core stats for later imputation
            if restore_hst_ast: logging.warning(f"因 restore_hst_ast=True，執行備選策略 (保留核心統計列)。")
            else: logging.warning(f"預計剩餘 ({rows_after_dropna}) < 閾值 ({min_rows_threshold})！執行備選策略。")

            # Still drop rows missing in the absolute must-drop list
            cols_to_drop_rows_priority = [c for c in cols_to_drop_rows_anyway if c in data_cleaned_final.columns]
            if cols_to_drop_rows_priority:
                rows_before_drop_priority = len(data_cleaned_final)
                data_cleaned_final.dropna(subset=cols_to_drop_rows_priority, inplace=True)
                rows_dropped_priority = rows_before_drop_priority - len(data_cleaned_final)
                logging.info(f"根據 COLS_TO_DROP_ROWS_IF_LOW_ROWS，移除了 {rows_dropped_priority} 行。")

            # Identify columns from the 'keep' list that still have NaNs
            impute_later_cols = [c for c in core_stats_to_keep if c in data_cleaned_final.columns and data_cleaned_final[c].isnull().any()]
            if impute_later_cols:
                logging.warning(f"以下核心統計列的缺失值將在特徵工程階段使用 '{config.IMPUTATION_STRATEGY_MEDIUM_MISSING}' 策略填充: {impute_later_cols}")
    else:
        logging.info("無中等缺失列 (MEDIUM_MISSING_COLS_FOR_ROW_REMOVAL) 需要處理。")

    logging.info(f"中缺失值處理完成，最終維度: {data_cleaned_final.shape}")

    # Save the final cleaned data before feature engineering
    try:
        final_cleaned_path = getattr(config, 'FINAL_CLEANED_DATA_OUTPUT_PATH', 'final_cleaned_football_data.csv')
        data_cleaned_final.to_csv(final_cleaned_path, index=False, encoding='utf-8-sig')
        logging.info(f"最終清理數據已保存至: {final_cleaned_path}")
    except Exception as e: logging.error(f"保存最終清理數據失敗: {e}")
    if data_cleaned_final.empty: logging.error("Stage 2 後數據為空！"); return None, None

    # === Stage 3: 特徵工程 (Plan Step 3 - 無篩選) ===
    logging.info(f"--- Stage 3: 特徵工程 (無篩選) ---")
    data_featured = None; all_generated_features = None # Renamed from selected_features
    try:
        # Pass the final cleaned data and the list of columns needing imputation
        data_featured, all_generated_features = generate_and_select_features(
            data_cleaned_final.copy(),
            impute_cols=impute_later_cols # Pass the list identified in Stage 2
        )
        if data_featured is None or not all_generated_features: # Check if feature list is returned
             raise ValueError("特徵生成失敗或未返回特徵列表。")

        logging.info(f"特徵工程完成，維度: {data_featured.shape}，生成 {len(all_generated_features)} 個特徵。")
        # Save data with all generated features
        try:
            features_path = getattr(config, 'DATA_WITH_FEATURES_PATH', os.path.join(config.OUTPUT_FOLDER, 'data_with_all_features.csv'))
            data_featured.to_csv(features_path, index=False, encoding='utf-8-sig')
            logging.info(f"帶特徵數據已保存至: {features_path}")
        except Exception as e: logging.warning(f"保存帶特徵數據失敗: {e}")
    except Exception as e: logging.error(f"Stage 3 特徵工程時出錯: {e}"); return None, None
    if data_featured is None or data_featured.empty: logging.error("Stage 3 後數據為空！"); return None, None

    # === Stage 4: 模型訓練、評估與優化 (Plan Step 4) ===
    logging.info(f"--- Stage 4: 模型訓練、評估與優化 ---")
    final_models = {}; evaluation_results = {}; all_predictions = {} # Store probabilities if needed
    data_for_training = data_featured # Use the data with all features
    features_for_training = all_generated_features # Use the full list of generated features

    all_probs_df = {}; all_top_n_df = {}

    # --- Train Models ---
    for model_type in config.MODELS_TO_TRAIN:
        if model_type.lower() == 'xgboost_classifier' and not XGBOOST_INSTALLED:
            logging.warning("跳過 XGBoost 訓練，因為庫未安裝。")
            continue
        # Add checks for other model types and their libraries if needed

        try:
            logging.info(f"\n=== 正在處理模型: {model_type} ===")
            # Determine if this specific model should be optimized
            should_optimize_this_model = optimize_models and model_type.lower() == config.MODEL_TO_OPTIMIZE.lower()

            model_pkg, eval_res, probs_df, topn_df = train_evaluate_optimize_model(
                data_for_training.copy(), # Pass data with all features
                features_for_training,    # Pass the full list of features
                model_type=model_type,
                optimize=should_optimize_this_model,
                apply_balancing=config.APPLY_DATA_BALANCING,
                balancing_method=config.BALANCING_METHOD
            )
            model_base_name = model_type.replace('_classifier', '') # Get base name for dictionary keys

            if model_pkg is not None: final_models[model_base_name] = model_pkg
            if eval_res is not None:
                evaluation_results[model_base_name] = eval_res
                logging.info(f"--- {model_base_name} 評估結果 ---")
                for metric, value in eval_res.items(): logging.info(f"  {metric}: {value:.4f}")
                # Store predictions if needed for analysis or ensemble
                if probs_df is not None: all_probs_df[model_base_name] = probs_df
                if topn_df is not None: all_top_n_df[model_base_name] = topn_df
            else:
                logging.warning(f"{model_type} 訓練或評估失敗。")
        except Exception as e: logging.error(f"處理模型 {model_type} 時發生未知錯誤: {e}")

    # --- Model Ensemble (Optional) ---
    # if config.ENABLE_ENSEMBLE and len(all_probs_df) >= 2:
    #      logging.info("--- 執行模型集成 ---")
    #      # ... (Ensemble logic would go here, using probabilities from all_probs_df) ...
    #      # Example: Weighted average of probabilities
    #      # final_ensemble_probs = ...
    #      # final_ensemble_topn = ...
    #      # eval_ensemble = evaluate_classification_model(...)
    #      # evaluation_results['ensemble'] = eval_ensemble
    #      pass

    logging.info("\n模型訓練和評估階段完成。")
    if not final_models:
        logging.error("沒有成功訓練任何模型。管道中止。")
        return None, None

    # === Stage 5: 錯誤分析 (Plan Step 5) ===
    if run_error_analysis and analyze_errors and load_for_analysis:
         logging.info(f"--- Stage 5: 錯誤分析 ---")
         model_to_analyze_name = None; best_acc = -1

         # Choose the best model based on evaluation results (e.g., highest accuracy)
         if evaluation_results:
              # Find model with highest CorrectScoreAcc, ignore ensemble for now
              valid_evals = {name: res for name, res in evaluation_results.items() if name != 'ensemble' and 'CorrectScoreAcc' in res and pd.notna(res['CorrectScoreAcc'])}
              if valid_evals:
                   model_to_analyze_name = max(valid_evals, key=lambda name: valid_evals[name]['CorrectScoreAcc'])
                   best_acc = valid_evals[model_to_analyze_name]['CorrectScoreAcc']
                   logging.info(f"選擇模型 '{model_to_analyze_name}' (準確率: {best_acc:.4f}) 進行錯誤分析。")
              else:
                   logging.warning("無有效評估結果可選擇模型進行分析。")
         else:
              logging.warning("無評估結果，無法選擇模型進行分析。")


         if model_to_analyze_name:
             # Check if the model chosen for analysis was the one optimized
             is_optimized_analysis = optimize_models and model_to_analyze_name == config.MODEL_TO_OPTIMIZE.replace('_classifier','')

             # Load the chosen model and its corresponding features (should be all_generated_features)
             model_pkg_loaded, features_loaded = load_for_analysis(model_to_analyze_name, config.OUTPUT_FOLDER, optimized=is_optimized_analysis)

             if model_pkg_loaded and features_loaded:
                 logging.info(f"加載模型 '{model_to_analyze_name}' 和 {len(features_loaded)} 個特徵進行分析。")
                 if 'FTHG_model' not in model_pkg_loaded or 'FTAG_model' not in model_pkg_loaded:
                      logging.error("加載用於分析的模型包不完整。")
                 else:
                      try:
                           # Prepare data for analysis (use data_featured which has all features)
                           # Ensure all necessary columns for analysis are present
                           cols_needed_analysis = list(features_loaded) + ['Date','HomeTeam','AwayTeam'] + config.TARGET_COLS + ['FTR'] # Add FTR if needed by analyzer
                           cols_present_analysis = [col for col in cols_needed_analysis if col in data_featured.columns]
                           missing_cols_analysis = set(cols_needed_analysis) - set(cols_present_analysis)
                           if missing_cols_analysis:
                                logging.error(f"分析所需的數據 data_featured 缺少列: {missing_cols_analysis}")
                           else:
                                data_subset_for_analysis = data_featured[cols_present_analysis].copy()
                                # Run analysis
                                analyze_errors(model_pkg_loaded, features_loaded, data_subset_for_analysis, model_to_analyze_name)
                      except Exception as e: logging.error(f"執行錯誤分析時出錯: {e}"); import traceback; traceback.print_exc()
             else:
                 logging.warning(f"無法加載模型 '{model_to_analyze_name}' 或其特徵列表進行錯誤分析。")
         else:
             logging.warning("無成功訓練的模型可供分析。")
    elif run_error_analysis:
         logging.warning("錯誤分析已啟用，但缺少 analyze_errors 或 load_for_analysis 函數。")


    logging.info(f"===== 完整管道執行完畢 =====")
    return final_models, evaluation_results

if __name__ == "__main__":
    # --- 配置運行選項 ---
    # 是否在訓練期間優化配置中指定的模型 (MODEL_TO_OPTIMIZE)?
    run_optimize = True # Set to True to run hyperparameter optimization
    # 是否在管道末尾運行錯誤分析?
    run_analysis = True # Set to True to run error analysis on the best model

    # --- 執行管道 ---
    final_models_trained, all_eval_results = run_full_pipeline(
        optimize_models=run_optimize,
        run_error_analysis=run_analysis
    )

    # --- 打印/保存評估結果摘要 ---
    if all_eval_results:
         print("\n--- 所有模型評估結果匯總 ---")
         try:
             eval_df = pd.DataFrame(all_eval_results).T # Transpose for better readability
             print(eval_df.to_markdown()) # Print as markdown table
             summary_path = os.path.join(config.OUTPUT_FOLDER, "model_evaluation_summary.csv")
             eval_df.to_csv(summary_path)
             print(f"\n評估摘要已保存至: {summary_path}")
         except Exception as e_print:
             print(f"打印/保存評估結果失敗: {e_print}")
    else:
         print("\n未生成任何模型的評估結果。")