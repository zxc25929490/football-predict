# data_quality_checker.py
import pandas as pd
import numpy as np
import logging
import os
import matplotlib.pyplot as plt
import seaborn as sns

try: import config
except ModuleNotFoundError: exit("錯誤：無法找到 config.py。")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 輔助函數 (fill_inf, correct_extreme - 保持不變) ---
def fill_inf(series, strategy='median', fill_value=0):
    if not isinstance(series, pd.Series) or not pd.api.types.is_numeric_dtype(series): return series
    if np.isinf(series).any():
        finite_values = series[np.isfinite(series)]; fill = fill_value
        if not finite_values.empty:
            if strategy=='median': fill = finite_values.median()
            elif strategy=='mean': fill = finite_values.mean()
        if pd.isna(fill): fill = fill_value
        return series.replace([np.inf, -np.inf], fill)
    return series

def correct_extreme(series, threshold, strategy='remove', cap_value=None, fill_value=None, name=""):
    """處理 Series 中的極端值 - 最終簡化版，強制字典查找"""
    # 輸入驗證
    if not isinstance(series, pd.Series) or not pd.api.types.is_numeric_dtype(series):
        return series, pd.Series(False, index=series.index)

    col_name = name if name else series.name
    extreme_mask = (series.abs() > threshold)
    count = extreme_mask.sum()
    series_corrected = series.copy() # 操作副本

    if count > 0:
        logging.warning(f"發現 {count} 個 '{col_name}' 絕對值 > {threshold}。策略: {strategy}")

        if strategy == 'cap':
            cap = cap_value if cap_value is not None else threshold
            series_corrected = series_corrected.clip(lower=-cap, upper=cap)
            logging.info(f"已 cap '{col_name}' at +/-{cap}。")
        elif strategy == 'fill' or strategy == 'median' or strategy == 'league_mean':
            calculated_fill = np.nan # 初始化

            # 1. 優先使用傳入的 fill_value (如果提供)
            if fill_value is not None:
                calculated_fill = fill_value
                logging.debug(f"使用指定的 fill_value ({fill_value}) 填充 '{col_name}'。")

            # 2. 其次，根據策略嘗試計算
            elif strategy == 'league_mean':
                if hasattr(config, 'LEAGUE_MEAN_STATS') and isinstance(config.LEAGUE_MEAN_STATS, dict):
                     calculated_fill = config.LEAGUE_MEAN_STATS.get(col_name) # 從字典獲取
                     if pd.isna(calculated_fill):
                          logging.warning(f"config.LEAGUE_MEAN_STATS 中無 '{col_name}'，嘗試中位數。")
                     else:
                          logging.debug(f"使用聯賽均值填充 '{col_name}'...")
                else:
                     logging.warning("config.py 中無 LEAGUE_MEAN_STATS 字典，嘗試中位數。")
            elif strategy == 'median':
                 finite_non_extreme = series_corrected[~extreme_mask & np.isfinite(series_corrected)]
                 if not finite_non_extreme.empty: calculated_fill = finite_non_extreme.median()
                 logging.debug(f"嘗試使用非極端值中位數填充 '{col_name}'...")

            # 3. 如果以上都失敗，使用最終後備值 0
            if pd.isna(calculated_fill):
                 fallback_fill = 0
                 logging.warning(f"無法計算填充值 for '{col_name}'，使用後備值 {fallback_fill}。")
                 calculated_fill = fallback_fill

            # 執行填充
            series_corrected[extreme_mask] = calculated_fill
            logging.info(f"已 fill '{col_name}' 極端值 with {calculated_fill:.2f}。")

        # 如果策略是 'remove'，則不修改 series_corrected，只返回 mask
        # 對於其他未知策略，也不修改

    # 返回修改後的 Series 和用於移除的 mask (僅當 strategy='remove' 時有效)
    return series_corrected, extreme_mask if strategy == 'remove' else pd.Series(False, index=series.index)


# --- check_and_clean_data_quality 函數 (確保調用 correct_extreme 時策略正確) ---
def check_and_clean_data_quality(df, output_folder):
    """執行數據質量檢查和清理 - 確保調用策略正確"""
    logging.info("--- Stage: 開始數據質量檢查與清理 (最終計劃) ---")
    if df is None or df.empty: logging.error("輸入 DataFrame 為空。"); return None, False

    original_rows = len(df)
    df_checked = df.copy()
    all_masks_to_remove = []
    needs_hst_ast_restore = False
    correction_strategy = config.EXTREME_VALUE_CORRECTION_STRATEGY # 從 config 獲取策略

    # --- 1. 檢查並處理極端統計值 ---
    logging.info(f"檢查極端值，策略: {correction_strategy}...")
    # FTHG/FTAG
    if 'FTHG' in df_checked.columns and config.EXTREME_FTHG_THRESHOLD is not None:
        df_checked['FTHG'], mask = correct_extreme(df_checked['FTHG'], config.EXTREME_FTHG_THRESHOLD, correction_strategy, name='FTHG')
        if correction_strategy == 'remove': all_masks_to_remove.append(mask)
    if 'FTAG' in df_checked.columns and config.EXTREME_FTAG_THRESHOLD is not None:
        df_checked['FTAG'], mask = correct_extreme(df_checked['FTAG'], config.EXTREME_FTAG_THRESHOLD, correction_strategy, name='FTAG')
        if correction_strategy == 'remove': all_masks_to_remove.append(mask)
    # HST/AST
    if 'HST' in df_checked.columns and config.EXTREME_HST_THRESHOLD is not None:
        df_checked['HST'], mask = correct_extreme(df_checked['HST'], config.EXTREME_HST_THRESHOLD, correction_strategy, name='HST')
        if correction_strategy == 'remove': all_masks_to_remove.append(mask)
    if 'AST' in df_checked.columns and config.EXTREME_HST_THRESHOLD is not None: # Use HST threshold for AST too for symmetry? Or define EXTREME_AST_THRESHOLD
        ast_threshold = getattr(config, 'EXTREME_AST_THRESHOLD', config.EXTREME_HST_THRESHOLD) # Use specific AST threshold if defined, else HST
        df_checked['AST'], mask = correct_extreme(df_checked['AST'], ast_threshold, correction_strategy, name='AST')
        if correction_strategy == 'remove': all_masks_to_remove.append(mask)

    # 處理 Inf (常見於效率計算)
    inf_cols = ['HomeShotEff', 'AwayShotEff'] # Add other potential Inf columns if generated earlier
    for col in inf_cols:
        if col in df_checked.columns:
             df_checked[col] = fill_inf(df_checked[col], strategy=config.INF_FILL_STRATEGY)

    # 執行移除 (僅當策略為 'remove')
    rows_removed_extreme = 0
    if all_masks_to_remove and correction_strategy == 'remove':
        # Ensure all masks have the same index as the current DataFrame
        valid_masks = [m for m in all_masks_to_remove if m.index.equals(df_checked.index)]
        if valid_masks:
            # Combine masks: a row is removed if *any* of the criteria were met
            combined_remove_mask = pd.concat(valid_masks, axis=1).any(axis=1)
            rows_removed_extreme = combined_remove_mask.sum()
            if rows_removed_extreme > 0:
                logging.info(f"移除 {rows_removed_extreme} 行含極端值的數據。")
                df_checked = df_checked[~combined_remove_mask]
        else:
            logging.warning("無法合併極端值 masks (索引不匹配或無效)。")


    # --- 2. 檢查比分分佈 ---
    if config.CHECK_SCORE_DISTRIBUTION and 'Date' in df_checked.columns and 'FTHG' in df_checked.columns and 'FTAG' in df_checked.columns:
        logging.info("檢查訓練/測試集比分分佈...")
        try: # 確保日期正確
            if not pd.api.types.is_datetime64_any_dtype(df_checked['Date']):
                df_checked['Date'] = pd.to_datetime(df_checked['Date'], errors='coerce')
                df_checked.dropna(subset=['Date'], inplace=True) # Drop rows where date conversion failed

            if not df_checked.empty:
                # *** 確保 time_based_split 可用 ***
                try: from model_trainer import time_based_split
                except ImportError:
                    logging.error("無法導入 time_based_split for score distribution check."); raise # If it fails, stop this check

                # Split data temporarily for distribution check
                train_df_qc, test_df_qc = time_based_split(df_checked, split_date=config.TEST_SPLIT_DATE)

                if not train_df_qc.empty and not test_df_qc.empty:
                     # Ensure scores are integers before converting to string
                     train_df_qc['Score'] = train_df_qc['FTHG'].fillna(-1).astype(int).astype(str)+'-'+train_df_qc['FTAG'].fillna(-1).astype(int).astype(str)
                     test_df_qc['Score'] = test_df_qc['FTHG'].fillna(-1).astype(int).astype(str)+'-'+test_df_qc['FTAG'].fillna(-1).astype(int).astype(str)
                     # Remove invalid scores if necessary (e.g., '-1-1')
                     train_df_qc = train_df_qc[~train_df_qc['Score'].str.contains('-1')]
                     test_df_qc = test_df_qc[~test_df_qc['Score'].str.contains('-1')]

                     train_dist = train_df_qc['Score'].value_counts(normalize=True)
                     test_dist = test_df_qc['Score'].value_counts(normalize=True)
                     dist_compare = pd.concat([train_dist, test_dist], axis=1, keys=['Train', 'Test']).fillna(0)
                     dist_compare['Diff'] = dist_compare['Test'] - dist_compare['Train']
                     logging.info("主要比分比例:")
                     logging.info("\n" + dist_compare.head(15).to_string())

                     # Check minimum frequency thresholds
                     if isinstance(config.MIN_SCORE_FREQ_THRESHOLD, dict):
                         for score, threshold in config.MIN_SCORE_FREQ_THRESHOLD.items():
                             train_freq = train_dist.get(score, 0)
                             if train_freq < threshold:
                                 logging.warning(f"!!! 訓練集比分 '{score}' 頻率 ({train_freq:.3f}) < 閾值 {threshold} !!!")
                                 needs_hst_ast_restore = True; # Trigger the flag for later handling
                                 logging.warning("觸發恢復標誌 (needs_hst_ast_restore=True).")
                     else:
                          logging.warning("MIN_SCORE_FREQ_THRESHOLD 未在 config 中定義為字典。")

                else:
                    logging.warning("無法比較比分分佈 (訓練/測試集為空或分割日期無效)。")
        except ImportError:
             pass # Already logged the error about missing time_based_split
        except Exception as e_dist:
            logging.warning(f"檢查比分分佈出錯: {e_dist}")


    # --- 3. 檢查賽季分佈 ---
    if config.CHECK_SEASON_DISTRIBUTION and 'Date' in df_checked.columns:
        logging.info("檢查賽季分佈...")
        try:
             df_temp_season = df_checked[['Date']].copy()
             if not pd.api.types.is_datetime64_any_dtype(df_temp_season['Date']):
                 df_temp_season['Date'] = pd.to_datetime(df_temp_season['Date'], errors='coerce')
             df_temp_season.dropna(subset=['Date'], inplace=True)

             if not df_temp_season.empty:
                 df_temp_season['Year'] = df_temp_season['Date'].dt.year
                 season_counts = df_temp_season['Year'].value_counts().sort_index()
                 logging.info("按年份統計:")
                 logging.info("\n" + season_counts.to_string())

                 # Plotting
                 plt.figure(figsize=(10, 5))
                 season_counts.plot(kind='bar')
                 plt.title('Matches per Year')
                 plt.xlabel("Year")
                 plt.ylabel("Number of Matches")
                 plt.tight_layout()
                 s_plot_fn=os.path.join(output_folder,"quality_check_season_dist.png")
                 plt.savefig(s_plot_fn)
                 logging.info(f"賽季分佈圖已保存至: {s_plot_fn}")
                 plt.close() # Close the plot to free memory
             else:
                 logging.warning("無有效日期數據繪製賽季分佈圖。")
        except Exception as e_season:
            logging.warning(f"繪製賽季分佈圖失敗: {e_season}")


    logging.info(f"質量檢查完成。共移除 {rows_removed_extreme} 行。最終維度: {df_checked.shape}")

    # Save the quality-checked data
    try:
        output_path = getattr(config, 'DATA_QUALITY_CHECKED_PATH', os.path.join(output_folder, 'data_quality_checked.csv'))
        df_checked.to_csv(output_path, index=False, encoding='utf-8-sig')
        logging.info(f"質量檢查數據已保存至: {output_path}")
    except Exception as e_save:
        logging.warning(f"保存質量檢查數據失敗: {e_save}")

    return df_checked, needs_hst_ast_restore