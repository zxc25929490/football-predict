# data_final_cleaner.py
import pandas as pd
import numpy as np
import logging
import os

# --- 配置 ---
# 輸入文件 (上一步清理的結果)
INPUT_CLEANED_DATA_FILE = "cleaned_football_data.csv"

# 閾值
THRESHOLD_MEDIUM_HIGH_MISSING = 30.0 # > 30% 缺失則移除列 (針對賠率)
THRESHOLD_MEDIUM_LOW_MISSING_MIN = 10.0 # 10% <= 缺失 <= 30% (移除行)
THRESHOLD_MEDIUM_LOW_MISSING_MAX = 30.0

# 輸出文件名
FINAL_CLEANED_DATA_FILE = "final_cleaned_football_data.csv"
REMOVED_MEDIUM_COLUMNS_FILE = "removed_medium_columns_report.csv"
FINAL_CLEANING_SUMMARY_FILE = "final_data_cleaning_summary.txt"

# 驗證配置
MIN_EXPECTED_ROWS = 20000 # 步驟 2 後期望的最小行數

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
    return missing_stats[missing_stats['MissingCount'] > 0].sort_values(
        'MissingPercentage', ascending=False
    )

def identify_odds_columns(columns):
    """
    根據常見模式粗略識別賠率列 (需要根據實際情況調整)
    一個更穩健的方法是維護一個已知的賠率列列表。
    """
    odds_patterns = ['H', 'D', 'A', 'Mx', 'Av', 'Bb', 'IW', 'LB', 'PS', 'WH', 'VC', 'B365', 'OU', '<', '>']
    # 避免將非賠率列（如 HTHG, FTHG, HomeTeam, MatchID）誤判
    non_odds_exact = ['HTHG', 'FTAG', 'FTHG', 'HTAG', 'HomeTeam', 'AwayTeam', 'MatchID', 'Referee', 'source_file', 'Date', 'FTR', 'HTR']
    non_odds_contain = ['Goals', 'Shots', 'Target', 'Corners', 'Fouls', 'Yellows', 'Reds', 'Eff', 'Prob', 'Rolling'] # 衍生特徵中可能包含 'H'/'A'

    odds_cols = []
    for col in columns:
        is_odds = False
        if col in non_odds_exact:
            continue
        if any(pattern in col for pattern in non_odds_contain):
            continue
        if any(pattern in col for pattern in odds_patterns):
            is_odds = True
        # 特殊處理，例如只有 H/D/A 但不是賠率的列
        # if col == '...': is_odds = False
        if is_odds:
            odds_cols.append(col)
    # logging.debug(f"Identified potential odds columns: {odds_cols}")
    # 手動添加/移除基於你的具體列表
    # 例如，根據你的描述，確保以下列被視為賠率用於移除決策：
    known_odds_to_check = [
        'LBH', 'LBD', 'LBA', 'BbMxAHA', 'BbAvAHH', 'BbMxAHH', 'BbAHh', 'BbAH', 'BbAvAHA',
        'BbMxH', 'BbAvH', 'BbMxD', 'BbAvD', 'BbMxA', 'BbAvA', 'BbMx>2.5', 'BbMx<2.5',
        'BbAv>2.5', 'BbAv<2.5', 'Bb1X2', 'BbOU',
        'PSH', 'PSD', 'PSA', 'PSCH', 'PSCA', 'PSCD'
    ]
    # 確保這些已知賠率列（如果存在於輸入中）被識別
    final_odds_cols = list(set(odds_cols) | set(known_odds_to_check).intersection(columns))
    logging.info(f"將基於以下識別出的賠率列進行 >{THRESHOLD_MEDIUM_HIGH_MISSING}% 缺失判斷: {final_odds_cols}")
    return final_odds_cols


# --- 主程序入口 ---
if __name__ == "__main__":
    logging.info("腳本啟動：執行中等缺失值數據清理流程。")

    # --- 加載上一步清理後的數據 ---
    if not os.path.exists(INPUT_CLEANED_DATA_FILE):
        logging.error(f"輸入文件 '{INPUT_CLEANED_DATA_FILE}' 未找到。請先運行上一步的清理腳本。")
        exit()

    try:
        logging.info(f"正在從 '{INPUT_CLEANED_DATA_FILE}' 加載數據...")
        df_input = pd.read_csv(INPUT_CLEANED_DATA_FILE)
        logging.info(f"成功加載數據。維度: {df_input.shape}")
    except Exception as e:
        logging.error(f"加載文件 '{INPUT_CLEANED_DATA_FILE}' 時出錯: {e}")
        exit()

    df_cleaned = df_input.copy() # 創建副本進行操作
    original_shape = df_cleaned.shape

    # --- 步驟 1: 移除缺失比例 > 30% 的賠率欄位 ---
    logging.info(f"--- 步驟 1: 移除缺失 > {THRESHOLD_MEDIUM_HIGH_MISSING}% 的賠率列 ---")
    missing_stats_step1 = calculate_missing_percentages(df_cleaned)

    # 識別所有缺失 > 30% 的列
    cols_over_30_missing = missing_stats_step1[
        missing_stats_step1['MissingPercentage'] > THRESHOLD_MEDIUM_HIGH_MISSING
    ].index.tolist()

    # 從這些列中，只選出賠率列
    potential_odds_cols_in_df = identify_odds_columns(df_cleaned.columns)
    odds_cols_to_remove = list(set(cols_over_30_missing) & set(potential_odds_cols_in_df))

    removed_medium_columns_info = pd.DataFrame() # 初始化報告
    if odds_cols_to_remove:
        # 從 missing_stats 中提取這些列的詳細信息用於報告
        removed_medium_columns_info = missing_stats_step1.loc[odds_cols_to_remove].reset_index().rename(columns={'index': 'ColumnName'})
        df_cleaned.drop(columns=odds_cols_to_remove, inplace=True)
        logging.info(f"移除了 {len(odds_cols_to_remove)} 個高缺失 ({'>' + str(THRESHOLD_MEDIUM_HIGH_MISSING)}%) 的賠率列。")
        logging.debug(f"移除的列: {odds_cols_to_remove}")
    else:
        logging.info(f"沒有發現需要移除的高缺失 ({'>' + str(THRESHOLD_MEDIUM_HIGH_MISSING)}%) 賠率列。")

    logging.info(f"步驟 1 後維度: {df_cleaned.shape}")

    # --- 步驟 2: 移除在 10%-30% 缺失列中有缺失值的行 ---
    logging.info(f"--- 步驟 2: 移除在 {THRESHOLD_MEDIUM_LOW_MISSING_MIN}%-{THRESHOLD_MEDIUM_LOW_MISSING_MAX}% 缺失列中有缺失值的行 ---")
    missing_stats_step2 = calculate_missing_percentages(df_cleaned)

    # 識別所有缺失在 10%-30% 範圍內的列
    cols_for_row_removal = missing_stats_step2[
        (missing_stats_step2['MissingPercentage'] >= THRESHOLD_MEDIUM_LOW_MISSING_MIN) &
        (missing_stats_step2['MissingPercentage'] <= THRESHOLD_MEDIUM_LOW_MISSING_MAX)
    ].index.tolist()

    rows_removed_step2_count = 0
    cols_triggering_removal_info = pd.DataFrame() # 初始化報告

    if cols_for_row_removal:
        cols_triggering_removal_info = missing_stats_step2.loc[cols_for_row_removal].reset_index().rename(columns={'index': 'ColumnName'})
        logging.info(f"將基於以下 {len(cols_for_row_removal)} 列檢查並移除缺失行:")
        logging.info("\n" + cols_triggering_removal_info.to_string())

        initial_rows_step2 = len(df_cleaned)
        # 執行移除行的操作
        df_cleaned.dropna(subset=cols_for_row_removal, inplace=True)
        rows_removed_step2_count = initial_rows_step2 - len(df_cleaned)
        logging.info(f"移除了 {rows_removed_step2_count} 行。")

        # 驗證剩餘行數
        remaining_rows = len(df_cleaned)
        logging.info(f"步驟 2 後維度: {df_cleaned.shape}")
        if remaining_rows < MIN_EXPECTED_ROWS:
            logging.warning(f"警告：剩餘行數 ({remaining_rows}) 低於預期最小值 ({MIN_EXPECTED_ROWS})！")
            logging.warning("可能需要重新評估步驟 2 的策略，例如僅針對部分列移除行。")
        else:
            logging.info(f"剩餘行數 ({remaining_rows}) 符合預期 (>={MIN_EXPECTED_ROWS})。")

    else:
        logging.info(f"沒有發現缺失在 {THRESHOLD_MEDIUM_LOW_MISSING_MIN}%-{THRESHOLD_MEDIUM_LOW_MISSING_MAX}% 範圍內的列，無需移除行。")

    # --- 步驟 3: 數據完整性驗證 ---
    logging.info("--- 步驟 3: 最終數據完整性驗證 ---")
    final_shape = df_cleaned.shape
    logging.info(f"最終數據維度: {final_shape[0]} 行, {final_shape[1]} 列")

    # 檢查是否還有任何缺失值
    final_missing_sum = df_cleaned.isnull().sum().sum()
    if final_missing_sum == 0:
        logging.info("數據完整性檢查通過：最終數據集已無缺失值。")
    else:
        logging.error(f"數據完整性檢查失敗：最終數據集仍包含 {final_missing_sum} 個缺失值！需要檢查清理邏輯。")
        # 打印出仍然包含缺失值的列
        final_missing_details = calculate_missing_percentages(df_cleaned)
        logging.error("包含缺失值的列詳情:")
        logging.error("\n" + final_missing_details.to_string())

    # 檢查核心特徵是否存在
    core_features_check = ['FTHG', 'FTAG', 'HomeTeam', 'AwayTeam', 'Date', 'B365H', 'IWH', 'VCH', 'HST', 'AST']
    missing_core = False
    for core in core_features_check:
        if core not in df_cleaned.columns:
            # 注意: HST/AST 等如果在 10-30% 範圍內且行被移除後數據量不足，可能根據你的策略被保留並帶有 NaN，
            # 但此腳本目標是完全移除，所以理論上這裡不應觸發。
            # 如果 B365H 等在上一步就被意外移除，這裡會報錯。
            logging.warning(f"核心/重要特徵 '{core}' 在最終數據集中不存在！")
            missing_core = True

    if not missing_core:
         logging.info("核心/重要特徵 (FTHG, FTAG, Date, B365H, IWH, VCH, HST, AST 等) 均存在於最終數據集中。")


    # (可選) 比較清理前後的統計數據分布 (需要加載原始數據或保存中間狀態)
    # try:
    #     logging.info("比較 FTHG, FTAG, HST (如果存在) 清理前後的描述性統計:")
    #     key_stats_cols = [col for col in ['FTHG', 'FTAG', 'HST'] if col in df_input.columns and col in df_cleaned.columns]
    #     if key_stats_cols:
    #          desc_before = df_input[key_stats_cols].describe()
    #          desc_after = df_cleaned[key_stats_cols].describe()
    #          logging.info("--- 清理前 ---")
    #          logging.info("\n" + desc_before.to_string())
    #          logging.info("--- 清理後 ---")
    #          logging.info("\n" + desc_after.to_string())
    # except Exception as e:
    #      logging.warning(f"比較統計數據時出錯: {e}")


    # --- 步驟 4: 保存清理後數據和報告 ---
    logging.info("--- 步驟 4: 保存最終清理後的數據和報告 ---")

    # 保存最終數據
    try:
        df_cleaned.to_csv(FINAL_CLEANED_DATA_FILE, index=False, encoding='utf-8-sig')
        logging.info(f"最終清理後的數據已保存至 '{FINAL_CLEANED_DATA_FILE}'")
    except Exception as e:
        logging.error(f"保存最終數據時出錯: {e}")

    # 保存移除的列報告 (步驟 1 移除的列)
    try:
        removed_medium_columns_info.to_csv(REMOVED_MEDIUM_COLUMNS_FILE, index=False, encoding='utf-8-sig')
        logging.info(f"移除的中等缺失列報告已保存至 '{REMOVED_MEDIUM_COLUMNS_FILE}'")
    except Exception as e:
        logging.error(f"保存移除列報告時出錯: {e}")

    # 生成並保存最終清理摘要文本文件
    try:
        with open(FINAL_CLEANING_SUMMARY_FILE, 'w', encoding='utf-8') as f:
            f.write("="*20 + " 最終數據清理摘要 " + "="*20 + "\n")
            f.write(f"輸入數據文件: {INPUT_CLEANED_DATA_FILE}\n")
            f.write(f"輸入數據維度: {original_shape[0]} 行, {original_shape[1]} 列\n")
            f.write("-" * 60 + "\n")
            f.write(f"步驟 1: 移除了 {len(removed_medium_columns_info)} 個高缺失 (> {THRESHOLD_MEDIUM_HIGH_MISSING}%) 的賠率列。\n")
            if not removed_medium_columns_info.empty:
                 f.write(removed_medium_columns_info.to_string(index=False) + "\n")
            f.write(f"   (詳見: {REMOVED_MEDIUM_COLUMNS_FILE})\n")
            f.write("-" * 60 + "\n")
            f.write(f"步驟 2: 基於 {len(cols_for_row_removal)} 列 ({THRESHOLD_MEDIUM_LOW_MISSING_MIN}%-{THRESHOLD_MEDIUM_LOW_MISSING_MAX}% 缺失) 移除了 {rows_removed_step2_count} 行。\n")
            if not cols_triggering_removal_info.empty:
                f.write("   觸發移除的列及其缺失率:\n")
                f.write(cols_triggering_removal_info.to_string(index=False) + "\n")
            f.write("-" * 60 + "\n")
            f.write(f"步驟 3: 完整性驗證 - 最終缺失值總數: {final_missing_sum}\n")
            f.write("-" * 60 + "\n")
            f.write(f"最終數據維度: {final_shape[0]} 行, {final_shape[1]} 列\n")
            f.write(f"   (最終數據保存於: {FINAL_CLEANED_DATA_FILE})\n")
            f.write("=" * 65 + "\n")
        logging.info(f"最終清理摘要已保存至 '{FINAL_CLEANING_SUMMARY_FILE}'")
    except Exception as e:
        logging.error(f"保存最終清理摘要時出錯: {e}")


    logging.info("腳本執行完畢。")