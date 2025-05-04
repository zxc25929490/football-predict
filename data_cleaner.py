# data_cleaner.py
import pandas as pd
import numpy as np
import logging
import os

# --- 配置 (可以稍後移至 config.py) ---
# 閾值
THRESHOLD_HIGH_MISSING = 50.0 # > 50% 缺失則移除列
THRESHOLD_LOW_MISSING = 10.0  # < 10% 缺失則移除行 (針對指定列)

# 用於觸發移除行的列 (基於你的描述，缺失比例 < 10%)
# 即使某些列（如 FTHG）實際缺失比例遠低於 10%，只要它們在此列表中，
# 任何包含這些列缺失值的行都將被移除。
CRITICAL_COLS_FOR_ROW_REMOVAL = [
    # 賠率相關 (<10%)
    'B365H', 'B365D', 'B365A',
    'IWH', 'IWD', 'IWA',
    'VCH', 'VCA', # 注意：你的描述只列了 VCH, VCA，如果 VCD 也在 <10% 範圍且重要，也應加入
    # VCD 也在 <10% (5.56%)，通常和 VCH/VCA 一起考慮，加入 VCD
    'VCD',

    # 非賠率核心特徵 (<10%)
    'FTHG', 'FTAG', 'HomeTeam', 'AwayTeam', 'Date', 'FTR',
    'HTHG', 'HTAG', 'HTR', 'HY', 'AY', 'HR', 'AR',
    'Referee'
]

# 輸出文件名
CLEANED_DATA_FILE = "cleaned_football_data.csv"
REMOVED_COLUMNS_FILE = "removed_columns_report.csv"
CLEANING_SUMMARY_FILE = "data_cleaning_summary.txt"

# --- 日誌設置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def calculate_missing_percentages(df):
    """計算 DataFrame 中每列的缺失值數量和百分比"""
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100
    missing_stats = pd.DataFrame({
        'MissingCount': missing_count,
        'MissingPercentage': missing_percentage
    })
    # 只保留包含缺失值的列，並按百分比排序，方便查看
    return missing_stats[missing_stats['MissingCount'] > 0].sort_values(
        'MissingPercentage', ascending=False
    )

def clean_data_by_missing_rules(df, threshold_high, threshold_low, critical_cols):
    """
    根據缺失值規則清理 DataFrame。

    Args:
        df (pd.DataFrame): 待清理的 DataFrame。
        threshold_high (float): 高缺失閾值（移除列）。
        threshold_low (float): 低缺失閾值（移除行）。
        critical_cols (list): 低缺失時觸發移除行的列名列表。

    Returns:
        tuple: (cleaned_df, removed_columns_info, rows_removed_count, medium_missing_cols_info)
               或在失敗時返回 (None, None, None, None)
    """
    if df is None or df.empty:
        logging.error("輸入的 DataFrame 為空，無法執行清理。")
        return None, None, None, None

    logging.info("--- 開始數據清理 ---")
    original_shape = df.shape
    original_cols = df.columns.tolist()
    logging.info(f"原始數據維度: {original_shape[0]} 行, {original_shape[1]} 列")

    # 創建一個副本進行操作，避免修改原始 DataFrame
    df_cleaned = df.copy()

    # --- 步驟 1: 識別並移除高缺失 (> threshold_high %) 的列 ---
    logging.info(f"步驟 1: 移除缺失比例 > {threshold_high}% 的列")
    initial_missing_stats = calculate_missing_percentages(df_cleaned) # 在副本上計算
    cols_to_remove_high = initial_missing_stats[
        initial_missing_stats['MissingPercentage'] > threshold_high
    ].index.tolist()

    removed_columns_info = initial_missing_stats.loc[cols_to_remove_high].reset_index().rename(columns={'index': 'ColumnName'})

    if cols_to_remove_high:
        df_cleaned.drop(columns=cols_to_remove_high, inplace=True)
        logging.info(f"移除了 {len(cols_to_remove_high)} 個高缺失列。")
        logging.debug(f"移除的列: {cols_to_remove_high}") # 使用 debug 級別記錄詳細列表
    else:
        logging.info("沒有發現需要移除的高缺失列。")

    logging.info(f"步驟 1 後維度: {df_cleaned.shape}")

    # --- 步驟 2: 處理低缺失 (< threshold_low %) 的列 (移除包含缺失值的行) ---
    logging.info(f"步驟 2: 移除在指定關鍵列中有缺失值的行 (基於 <{threshold_low}% 規則應用)")

    # 確保 critical_cols 中的列確實存在於當前的 df_cleaned 中
    effective_critical_cols = [col for col in critical_cols if col in df_cleaned.columns]
    if not effective_critical_cols:
        logging.warning("指定的關鍵列都不存在於當前 DataFrame 中，無法執行行移除。")
        rows_removed_count = 0
    else:
        initial_rows = len(df_cleaned)
        logging.info(f"將基於以下列檢查並移除缺失行: {effective_critical_cols}")
        df_cleaned.dropna(subset=effective_critical_cols, inplace=True)
        rows_removed_count = initial_rows - len(df_cleaned)
        logging.info(f"移除了 {rows_removed_count} 行，因為它們在關鍵列中包含缺失值。")

    logging.info(f"步驟 2 後維度: {df_cleaned.shape}")

    # --- 步驟 3: 識別中缺失 (threshold_low % - threshold_high %) 的列 (暫緩處理) ---
    logging.info(f"步驟 3: 識別缺失比例在 {threshold_low}% 到 {threshold_high}% 之間的列 (暫緩處理)")
    final_missing_stats = calculate_missing_percentages(df_cleaned) # 在最終清理後的數據上計算
    medium_missing_cols_info = final_missing_stats[
        (final_missing_stats['MissingPercentage'] >= threshold_low) &
        (final_missing_stats['MissingPercentage'] <= threshold_high)
    ].reset_index().rename(columns={'index': 'ColumnName'})

    if not medium_missing_cols_info.empty:
        logging.info(f"發現 {len(medium_missing_cols_info)} 個中等缺失列，將在後續步驟處理:")
        logging.info("\n" + medium_missing_cols_info.to_string())
    else:
        logging.info("沒有發現需要暫緩處理的中等缺失列。")

    # --- 步驟 4: 數據完整性驗證 (基本) ---
    logging.info("步驟 4: 驗證清理後數據的基本完整性")
    final_shape = df_cleaned.shape
    remaining_cols = df_cleaned.columns.tolist()
    logging.info(f"最終數據維度: {final_shape[0]} 行, {final_shape[1]} 列")
    logging.info(f"保留的列數: {len(remaining_cols)}")

    # 檢查核心目標變量是否存在且無缺失
    core_targets = ['FTHG', 'FTAG']
    for target in core_targets:
        if target not in df_cleaned.columns:
            logging.warning(f"核心目標變量 '{target}' 在清理後丟失！")
        elif df_cleaned[target].isnull().any():
            logging.warning(f"核心目標變量 '{target}' 在清理後仍包含缺失值！")
        else:
            logging.info(f"核心目標變量 '{target}' 完整無缺失。")

    logging.info("--- 數據清理完成 ---")

    return df_cleaned, removed_columns_info, rows_removed_count, medium_missing_cols_info

# --- 主程序入口 ---
if __name__ == "__main__":
    logging.info("腳本啟動：執行數據清理流程。")

    # **重要**：假設你已經運行了 data_checker.py 並得到了合併後的 DataFrame
    # 你需要在這裡加載它。例如，如果 data_checker.py 保存了合併文件：
    # combined_data_file = "combined_data.csv" # 假設 checker 保存了這個文件
    # if os.path.exists(combined_data_file):
    #     logging.info(f"正在加載合併後的數據從 {combined_data_file}...")
    #     try:
    #         # 重新運行 data_checker 里的加载逻辑，确保一致性
    #         from data_checker import load_all_csvs_in_folder # 導入之前的函數
    #         combined_df = load_all_csvs_in_folder(DATA_FOLDER) # 使用 checker 里的 DATA_FOLDER
    #     except ImportError:
    #         logging.error("無法導入 'data_checker'。請確保該文件存在且在 Python 路徑中。")
    #         combined_df = None
    #     except Exception as e:
    #          logging.error(f"加載合併數據時出錯: {e}")
    #          combined_df = None
    # else:
    #     logging.error(f"合併數據文件 '{combined_data_file}' 不存在。請先運行 data_checker.py。")
    #     combined_df = None

    # --- 為了直接運行，這裡重新執行加載邏輯 ---
    # 如果 data_checker.py 就在旁邊，可以導入函數，否則複製其核心邏輯
    try:
        from data_checker import load_all_csvs_in_folder # 嘗試導入
        DATA_FOLDER = "data" # 確保 DATA_FOLDER 在這裡定義或從 config 導入
        logging.info(f"正在從 '{DATA_FOLDER}' 加載並合併所有 CSV 文件...")
        combined_df = load_all_csvs_in_folder(DATA_FOLDER)
    except ImportError:
         logging.error("無法從 data_checker.py 導入 'load_all_csvs_in_folder'。請確保文件存在。")
         combined_df = None # 或者在此處複製粘貼 load_all_csvs_in_folder 的代碼
    # --- 結束加載邏輯 ---


    if combined_df is not None:
        # 執行清理
        cleaned_df, removed_cols_report, removed_rows_count, medium_missing_report = \
            clean_data_by_missing_rules(
                combined_df,
                THRESHOLD_HIGH_MISSING,
                THRESHOLD_LOW_MISSING,
                CRITICAL_COLS_FOR_ROW_REMOVAL
            )

        if cleaned_df is not None:
            # --- 步驟 5: 保存清理後數據和報告 ---
            logging.info("步驟 5: 保存清理後的數據和報告")

            # 保存清理後的數據
            try:
                cleaned_df.to_csv(CLEANED_DATA_FILE, index=False, encoding='utf-8-sig')
                logging.info(f"清理後的數據已保存至 '{CLEANED_DATA_FILE}'")
            except Exception as e:
                logging.error(f"保存清理數據時出錯: {e}")

            # 保存移除的列報告
            try:
                removed_cols_report.to_csv(REMOVED_COLUMNS_FILE, index=False, encoding='utf-8-sig')
                logging.info(f"移除的列報告已保存至 '{REMOVED_COLUMNS_FILE}'")
            except Exception as e:
                logging.error(f"保存移除列報告時出錯: {e}")

            # 生成並保存清理摘要文本文件
            try:
                final_shape = cleaned_df.shape
                with open(CLEANING_SUMMARY_FILE, 'w', encoding='utf-8') as f:
                    f.write("="*20 + " 數據清理摘要 " + "="*20 + "\n")
                    f.write(f"原始數據維度: {combined_df.shape[0]} 行, {combined_df.shape[1]} 列\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"步驟 1: 移除了 {len(removed_cols_report)} 個高缺失 (> {THRESHOLD_HIGH_MISSING}%) 列。\n")
                    f.write(f"   (詳見: {REMOVED_COLUMNS_FILE})\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"步驟 2: 移除了 {removed_rows_count} 行 (因關鍵列缺失 < {THRESHOLD_LOW_MISSING}% 規則)。\n")
                    f.write(f"   基於列: {CRITICAL_COLS_FOR_ROW_REMOVAL}\n") # 列出用於移除的列
                    f.write("-" * 50 + "\n")
                    f.write(f"步驟 3: 識別出 {len(medium_missing_report)} 個中等缺失 ({THRESHOLD_LOW_MISSING}%-{THRESHOLD_HIGH_MISSING}%) 列 (暫緩處理):\n")
                    if not medium_missing_report.empty:
                        f.write(medium_missing_report.to_string(index=False) + "\n")
                    else:
                        f.write("   無\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"最終數據維度: {final_shape[0]} 行, {final_shape[1]} 列\n")
                    f.write(f"   (數據保存於: {CLEANED_DATA_FILE})\n")
                    f.write("=" * 55 + "\n")
                logging.info(f"清理摘要已保存至 '{CLEANING_SUMMARY_FILE}'")
            except Exception as e:
                logging.error(f"保存清理摘要時出錯: {e}")

    else:
        logging.error("未能加載合併數據，無法執行清理流程。")

    logging.info("腳本執行完畢。")