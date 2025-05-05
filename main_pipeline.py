# main_pipeline.py
import logging
import pandas as pd
import numpy as np
import os
import config
import joblib # Needed for loading/saving features/models
import matplotlib.pyplot as plt # For plotting importance
import seaborn as sns # For plotting importance

# --- 導入模塊 ---
try: from data_quality_checker import check_and_clean_data_quality
except ImportError: logging.error("無法導入 data_quality_checker."); check_and_clean_data_quality = None
try: from feature_generator import generate_and_select_features
except ImportError: logging.error("無法導入 feature_generator."); generate_and_select_features = None
try: from model_trainer import train_evaluate_optimize_model, time_based_split
except ImportError: logging.error("無法導入 model_trainer."); train_evaluate_optimize_model = None; time_based_split = None
try: from error_analyzer import analyze_errors, load_model_and_features as load_for_analysis
except ImportError: logging.error("無法導入 error_analyzer."); analyze_errors = None; load_for_analysis = None
try: import xgboost as xgb; XGBOOST_INSTALLED = True
except ImportError: XGBOOST_INSTALLED = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_full_pipeline(optimize_models=False, run_error_analysis=True, run_feature_selection=config.RUN_FEATURE_SELECTION_AFTER_TRAINING):
    """執行完整的數據處理、特徵工程、質量檢查、模型訓練和可選的特徵選擇流程"""
    logging.info(f"===== 開始完整足球預測管道 =====")
    logging.info(f"模型優化: {'啟用' if optimize_models else '禁用'}. 錯誤分析: {'啟用' if run_error_analysis else '禁用'}. 特徵選擇: {'啟用' if run_feature_selection else '禁用'}")

    if not all([check_and_clean_data_quality, generate_and_select_features, train_evaluate_optimize_model]):
        logging.error("缺少必要模塊，管道中止。"); return None, None

    # === Stage 0: 加載 Lv1 清理數據 ===
    # (Code identical to previous version)
    cleaned_lv1_path = getattr(config, 'CLEANED_DATA_LV1_PATH', 'cleaned_football_data_lv1.csv')
    if not os.path.exists(cleaned_lv1_path):
        logging.error(f"輸入文件 '{cleaned_lv1_path}' 不存在！")
        return None, None
    logging.info(f"--- Stage 0: 加載 '{cleaned_lv1_path}' ---")
    data_lv1 = None
    try:
        data_lv1 = pd.read_csv(cleaned_lv1_path, low_memory=False)
        logging.info(f"加載維度: {data_lv1.shape}")
    except Exception as e: logging.error(f"Stage 0 加載數據時出錯: {e}"); return None, None
    if data_lv1 is None or data_lv1.empty: logging.error("Stage 0 後數據為空！"); return None, None

    # === Stage 1: 數據質量檢查 ===
    # (Code identical to previous version)
    logging.info(f"--- Stage 1: 數據質量檢查 ---")
    data_quality_checked = None; restore_hst_ast = False
    try:
        data_quality_checked, restore_hst_ast = check_and_clean_data_quality(data_lv1.copy(), config.OUTPUT_FOLDER)
        if data_quality_checked is None or data_quality_checked.empty: raise ValueError("質量檢查後數據為空。")
        logging.info(f"質量檢查完成，數據維度: {data_quality_checked.shape}")
        if restore_hst_ast: logging.warning("觸發恢復標誌！")
    except Exception as e: logging.error(f"Stage 1 出錯: {e}"); return None, None

    # === Stage 2: 處理中缺失值 ===
    # (Code identical to previous version)
    logging.info(f"--- Stage 2: 處理中等缺失值 ---")
    data_cleaned_final = data_quality_checked.copy()
    cols_to_remove = getattr(config, 'HIGH_MISSING_ODDS_COLS_TO_REMOVE', [])
    cols_to_check_rows = getattr(config, 'MEDIUM_MISSING_COLS_FOR_ROW_REMOVAL', [])
    min_rows_threshold = getattr(config, 'MIN_ROWS_THRESHOLD_AFTER_CLEANING', 1000)
    core_stats_to_keep = getattr(config, 'CORE_STATS_COLS_TO_KEEP_IF_LOW_ROWS', [])
    cols_to_drop_rows_anyway = getattr(config, 'COLS_TO_DROP_ROWS_IF_LOW_ROWS', [])
    impute_later_cols = []
    cols_to_remove_present = [c for c in cols_to_remove if c in data_cleaned_final.columns]
    if cols_to_remove_present:
        data_cleaned_final.drop(columns=cols_to_remove_present, inplace=True)
        logging.info(f"移除 {len(cols_to_remove_present)} 個高缺失列。")
    cols_to_check_rows_present = [c for c in cols_to_check_rows if c in data_cleaned_final.columns]
    if cols_to_check_rows_present:
        rows_before_check = len(data_cleaned_final)
        rows_after_dropna = len(data_cleaned_final.dropna(subset=cols_to_check_rows_present))
        if rows_after_dropna >= min_rows_threshold and not restore_hst_ast:
            logging.info(f"執行移除缺失行策略。")
            data_cleaned_final.dropna(subset=cols_to_check_rows_present, inplace=True)
            logging.info(f"移除了 {rows_before_check - len(data_cleaned_final)} 行。")
        else:
            if restore_hst_ast: logging.warning(f"因 restore_hst_ast=True，執行備選策略。")
            else: logging.warning(f"預計剩餘 < {min_rows_threshold}！執行備選策略。")
            cols_to_drop_rows_priority = [c for c in cols_to_drop_rows_anyway if c in data_cleaned_final.columns]
            if cols_to_drop_rows_priority:
                rows_before_drop_priority = len(data_cleaned_final)
                data_cleaned_final.dropna(subset=cols_to_drop_rows_priority, inplace=True)
                logging.info(f"根據 COLS_TO_DROP_ROWS_IF_LOW_ROWS，移除了 {rows_before_drop_priority - len(data_cleaned_final)} 行。")
            impute_later_cols = [c for c in core_stats_to_keep if c in data_cleaned_final.columns and data_cleaned_final[c].isnull().any()]
            if impute_later_cols: logging.warning(f"以下列缺失值將在特徵工程填充: {impute_later_cols}")
    logging.info(f"中缺失值處理完成，最終維度: {data_cleaned_final.shape}")
    try:
        final_cleaned_path = getattr(config, 'FINAL_CLEANED_DATA_OUTPUT_PATH', 'final_cleaned_football_data.csv')
        data_cleaned_final.to_csv(final_cleaned_path, index=False, encoding='utf-8-sig')
        logging.info(f"最終清理數據已保存至: {final_cleaned_path}")
    except Exception as e: logging.error(f"保存最終清理數據失敗: {e}")
    if data_cleaned_final.empty: logging.error("Stage 2 後數據為空！"); return None, None

    # === Stage 3: 特徵工程 ===
    # (Code identical to previous version - generates ALL features)
    logging.info(f"--- Stage 3: 特徵工程 (生成所有特徵) ---")
    data_featured = None; all_generated_features = None
    try:
        data_featured, all_generated_features = generate_and_select_features(
            data_cleaned_final.copy(), impute_cols=impute_later_cols
        )
        if data_featured is None or not all_generated_features:
             raise ValueError("特徵生成失敗或未返回特徵列表。")
        logging.info(f"特徵工程完成，維度: {data_featured.shape}，生成 {len(all_generated_features)} 個特徵。")
        try:
            features_path = getattr(config, 'DATA_WITH_FEATURES_PATH', os.path.join(config.OUTPUT_FOLDER, 'data_with_all_features.csv'))
            data_featured.to_csv(features_path, index=False, encoding='utf-8-sig')
            logging.info(f"帶特徵數據已保存至: {features_path}")
        except Exception as e: logging.warning(f"保存帶特徵數據失敗: {e}")
    except Exception as e: logging.error(f"Stage 3 出錯: {e}"); return None, None
    if data_featured is None or data_featured.empty: logging.error("Stage 3 後數據為空！"); return None, None

    # === Stage 4: 模型訓練、評估與優化 ===
    # (Code identical to previous version - trains on ALL generated features)
    logging.info(f"--- Stage 4: 模型訓練、評估與優化 (使用所有特徵) ---")
    final_models = {}; evaluation_results = {}; all_predictions = {}
    data_for_training = data_featured
    features_for_training = all_generated_features # Use the full list
    all_probs_df = {}; all_top_n_df = {}
    trained_model_info = {} # Store info about the trained model for selection step

    for model_type in config.MODELS_TO_TRAIN:
        if model_type.lower() == 'xgboost_classifier' and not XGBOOST_INSTALLED:
            logging.warning("跳過 XGBoost 訓練，因為庫未安裝。")
            continue
        try:
            logging.info(f"\n=== 正在處理模型: {model_type} ===")
            should_optimize_this_model = optimize_models and model_type.lower() == config.MODEL_TO_OPTIMIZE.lower()
            model_pkg, eval_res, probs_df, topn_df = train_evaluate_optimize_model(
                data_for_training.copy(), features_for_training, model_type=model_type,
                optimize=should_optimize_this_model,
                apply_balancing=config.APPLY_DATA_BALANCING, balancing_method=config.BALANCING_METHOD
            )
            model_base_name = model_type.replace('_classifier', '')
            if model_pkg is not None:
                 final_models[model_base_name] = model_pkg
                 # Store info needed for selection later
                 trained_model_info[model_base_name] = {
                     'optimized': should_optimize_this_model,
                     'features_used': features_for_training # Save the list of features used
                 }
            if eval_res is not None:
                evaluation_results[model_base_name] = eval_res
                logging.info(f"--- {model_base_name} 評估結果 ---")
                for metric, value in eval_res.items(): logging.info(f"  {metric}: {value:.4f}")
                if probs_df is not None: all_probs_df[model_base_name] = probs_df
                if topn_df is not None: all_top_n_df[model_base_name] = topn_df
            else: logging.warning(f"{model_type} 訓練或評估失敗。")
        except Exception as e: logging.error(f"處理模型 {model_type} 時出錯: {e}")
    logging.info("\n模型訓練和評估階段完成。")
    if not final_models:
        logging.error("沒有成功訓練任何模型。管道中止。")
        return None, None

    # === Stage 4.5: 特徵重要性分析與篩選 (基於已訓練模型) ===
    if run_feature_selection:
        logging.info(f"--- Stage 4.5: 特徵重要性分析與篩選 ---")
        model_to_analyze = config.MODEL_TO_OPTIMIZE.replace('_classifier', '')
        if model_to_analyze in final_models and model_to_analyze in trained_model_info:
            logging.info(f"對模型 '{model_to_analyze}' 進行分析...")
            model_pkg_select = final_models[model_to_analyze]
            features_used_full = trained_model_info[model_to_analyze]['features_used']
            model_fthg_select = model_pkg_select.get('FTHG_model')
            model_ftag_select = model_pkg_select.get('FTAG_model')

            if model_fthg_select and model_ftag_select and isinstance(model_fthg_select, xgb.XGBClassifier):
                try:
                    importance_fthg = pd.Series(model_fthg_select.feature_importances_, index=features_used_full).sort_values(ascending=False)
                    importance_ftag = pd.Series(model_ftag_select.feature_importances_, index=features_used_full).sort_values(ascending=False)
                    combined_importance = pd.DataFrame({'FTHG': importance_fthg, 'FTAG': importance_ftag})
                    combined_importance['Average'] = combined_importance.mean(axis=1)
                    combined_importance = combined_importance.sort_values('Average', ascending=False)

                    logging.info("\n特徵重要性分析完成 (Top 20):")
                    logging.info(combined_importance['Average'].head(20).to_string())

                    # Plotting
                    try:
                        plt.figure(figsize=(10, max(10, len(combined_importance) // 4))) # Adjust height
                        sns.barplot(x=combined_importance['Average'].head(config.N_FEATURES_AFTER_IMPORTANCE),
                                    y=combined_importance.index[:config.N_FEATURES_AFTER_IMPORTANCE])
                        plt.title(f'Average Feature Importance (Top {config.N_FEATURES_AFTER_IMPORTANCE}) for {model_to_analyze}')
                        plt.tight_layout()
                        plot_path = os.path.join(config.OUTPUT_FOLDER, f'{model_to_analyze}_feature_importance.png')
                        plt.savefig(plot_path)
                        plt.close()
                        logging.info(f"特徵重要性圖已保存至: {plot_path}")
                    except Exception as e_plot:
                        logging.warning(f"繪製特徵重要性圖失敗: {e_plot}")


                    # Select Top N Features
                    n_features_to_keep = config.N_FEATURES_AFTER_IMPORTANCE
                    selected_features_imp = combined_importance.head(n_features_to_keep).index.tolist()
                    logging.info(f"根據重要性初步選定 {len(selected_features_imp)} 個特徵。")

                    # Optional: Remove Redundant Odds based on importance comparison
                    final_selected_features = selected_features_imp.copy()
                    redundant_odds_to_check = config.REDUNDANT_ODDS_TO_CHECK
                    removed_redundant_count = 0
                    for odd in redundant_odds_to_check:
                        if odd in final_selected_features: # Check if the redundant odd is in our selected list
                            b365_equiv = 'B365' + odd[-1] # Find B365 equivalent (e.g., IWH -> B365H)
                            if b365_equiv in final_selected_features: # Check if B365 equivalent is also selected
                                # Get importance scores (handle missing keys gracefully)
                                odd_importance = combined_importance.loc[odd, 'Average'] if odd in combined_importance.index else 0
                                b365_importance = combined_importance.loc[b365_equiv, 'Average'] if b365_equiv in combined_importance.index else 0
                                # Remove the redundant odd if its importance is less than or equal to B365's
                                if odd_importance <= b365_importance:
                                    final_selected_features.remove(odd)
                                    removed_redundant_count += 1
                                    logging.debug(f"移除冗餘賠率特徵: {odd} (重要性: {odd_importance:.4f}) 因為 {b365_equiv} (重要性: {b365_importance:.4f}) 更重要或同等重要。")

                    if removed_redundant_count > 0:
                         logging.info(f"移除了 {removed_redundant_count} 個冗餘賠率特徵。")
                    logging.info(f"最終選定 {len(final_selected_features)} 個特徵。")

                    # Save the selected feature list
                    selected_features_filename = os.path.join(config.OUTPUT_FOLDER, f'{model_to_analyze}_features_selected.joblib')
                    try:
                        joblib.dump(final_selected_features, selected_features_filename)
                        logging.info(f"篩選後的特徵列表已保存至: {selected_features_filename}")
                    except Exception as e_save:
                        logging.error(f"保存篩選後的特徵列表失敗: {e_save}")

                except Exception as e_importance:
                    logging.error(f"計算或處理特徵重要性時出錯: {e_importance}")
            else:
                logging.warning(f"模型 '{model_to_analyze}' 不是 XGBoostClassifier 或模型加載失敗，跳過特徵重要性分析。")
        else:
            logging.warning(f"無法找到模型 '{model_to_analyze}' 的訓練信息，跳過特徵選擇。")
    else:
        logging.info("跳過訓練後特徵選擇步驟。")


    # === Stage 5: 錯誤分析 ===
    # (Code identical to previous version)
    if run_error_analysis and analyze_errors and load_for_analysis:
         logging.info(f"--- Stage 5: 錯誤分析 ---")
         model_to_analyze_name = None; best_acc = -1
         if evaluation_results:
              valid_evals = {name: res for name, res in evaluation_results.items() if name != 'ensemble' and 'CorrectScoreAcc' in res and pd.notna(res['CorrectScoreAcc'])}
              if valid_evals:
                   model_to_analyze_name = max(valid_evals, key=lambda name: valid_evals[name]['CorrectScoreAcc'])
                   best_acc = valid_evals[model_to_analyze_name]['CorrectScoreAcc']
                   logging.info(f"選擇模型 '{model_to_analyze_name}' (準確率: {best_acc:.4f}) 進行錯誤分析。")
              else: logging.warning("無有效評估結果可選擇模型進行分析。")
         else: logging.warning("無評估結果，無法選擇模型進行分析。")

         if model_to_analyze_name:
             is_optimized_analysis = optimize_models and model_to_analyze_name == config.MODEL_TO_OPTIMIZE.replace('_classifier','')
             # *** Load features used by THIS model (could be full or selected) ***
             features_file_to_load = os.path.join(config.OUTPUT_FOLDER, f'{model_to_analyze_name}_features.joblib') # Default to full list
             selected_features_path = os.path.join(config.OUTPUT_FOLDER, f'{model_to_analyze_name}_features_selected.joblib')
             if os.path.exists(selected_features_path) and run_feature_selection: # Prefer selected list if it exists and selection was run
                 features_file_to_load = selected_features_path
                 logging.info(f"錯誤分析將使用篩選後的特徵列表: {features_file_to_load}")

             model_pkg_loaded, features_loaded = load_for_analysis(model_to_analyze_name, config.OUTPUT_FOLDER, optimized=is_optimized_analysis, features_path_override=features_file_to_load)

             if model_pkg_loaded and features_loaded:
                 logging.info(f"加載模型 '{model_to_analyze_name}' 和 {len(features_loaded)} 個特徵進行分析。")
                 if 'FTHG_model' not in model_pkg_loaded or 'FTAG_model' not in model_pkg_loaded:
                      logging.error("加載用於分析的模型包不完整。")
                 else:
                      try:
                           cols_needed_analysis = list(features_loaded) + ['Date','HomeTeam','AwayTeam'] + config.TARGET_COLS + ['FTR']
                           cols_present_analysis = [col for col in cols_needed_analysis if col in data_featured.columns]
                           missing_cols_analysis = set(cols_needed_analysis) - set(cols_present_analysis)
                           if missing_cols_analysis:
                                logging.error(f"分析所需的數據 data_featured 缺少列: {missing_cols_analysis}")
                           else:
                                data_subset_for_analysis = data_featured[cols_present_analysis].copy()
                                analyze_errors(model_pkg_loaded, features_loaded, data_subset_for_analysis, model_to_analyze_name)
                      except Exception as e: logging.error(f"執行錯誤分析時出錯: {e}"); import traceback; traceback.print_exc()
             else:
                 logging.warning(f"無法加載模型 '{model_to_analyze_name}' 或特徵 ({features_file_to_load})。")
         else: logging.warning("無成功訓練的模型可供分析。")
    elif run_error_analysis:
         logging.warning("錯誤分析已啟用，但缺少 analyze_errors 或 load_for_analysis 函數。")


    logging.info(f"===== 完整管道執行完畢 =====")
    return final_models, evaluation_results

# --- error_analyzer function (needed by main_pipeline if run_error_analysis=True) ---
# Minimal placeholder if the actual file is missing
if analyze_errors is None:
    def analyze_errors(model_pkg, features, data, model_name):
        logging.warning("analyze_errors 函數未找到，跳過錯誤分析。")
        pass
if load_for_analysis is None:
     def load_for_analysis(model_base_name, output_folder, optimized=True, features_path_override=None):
         logging.warning("load_for_analysis 函數未找到，無法加載模型進行分析。")
         return None, None

if __name__ == "__main__":
    run_optimize = True # 是否運行超參數優化?
    run_analysis = True # 是否運行訓練後錯誤分析?
    run_selection = config.RUN_FEATURE_SELECTION_AFTER_TRAINING # 是否運行特徵選擇? (從config讀取)

    final_models_trained, all_eval_results = run_full_pipeline(
        optimize_models=run_optimize,
        run_error_analysis=run_analysis,
        run_feature_selection=run_selection
    )

    if all_eval_results:
         print("\n--- 所有模型評估結果匯總 ---")
         try:
             eval_df = pd.DataFrame(all_eval_results).T
             print(eval_df.to_markdown())
             summary_path = os.path.join(config.OUTPUT_FOLDER, "model_evaluation_summary.csv")
             eval_df.to_csv(summary_path)
             print(f"\n評估摘要已保存至: {summary_path}")
         except Exception as e_print:
             print(f"打印/保存評估結果失敗: {e_print}")
    else:
         print("\n未生成任何模型的評估結果。")