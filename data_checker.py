# data_checker.py
import os
import pandas as pd
from glob import glob
import logging

# --- 配置 ---
DATA_FOLDER = "data"  # 指定你的數據文件夾路徑
OUTPUT_REPORT_FILE = "missing_values_report.csv" # 報告輸出文件名

# --- 日誌設置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_all_csvs_in_folder(data_folder):
    """
    加載指定文件夾內的所有 CSV 文件並合併。

    Args:
        data_folder (str): 包含 CSV 文件的文件夾路徑。

    Returns:
        pandas.DataFrame or None: 合併後的 DataFrame，如果沒有加載成功則返回 None。
    """
    all_csv_files = glob(os.path.join(data_folder, "*.csv")) # 查找所有 .csv 文件
    if not all_csv_files:
        logging.error(f"在 '{data_folder}' 文件夾中未找到任何 CSV 文件。")
        return None

    df_list = []
    logging.info(f"在 '{data_folder}' 中找到 {len(all_csv_files)} 個 CSV 文件，嘗試加載...")

    for f in all_csv_files:
        filename = os.path.basename(f)
        try:
            # 嘗試用默認 UTF-8 編碼讀取
            df_temp = pd.read_csv(f, low_memory=False) # low_memory=False 可以避免 DtypeWarning
            logging.info(f"成功加載: {filename} (shape: {df_temp.shape})")
            # 添加來源文件名列，方便追溯
            df_temp['source_file'] = filename
            df_list.append(df_temp)
        except UnicodeDecodeError:
            # 如果 UTF-8 失敗，嘗試常見的備用編碼
            try:
                logging.warning(f"文件 '{filename}' 的 UTF-8 解碼失敗，嘗試使用 'ISO-8859-1' 編碼...")
                df_temp = pd.read_csv(f, encoding='ISO-8859-1', low_memory=False)
                logging.info(f"成功加載 (使用 ISO-8859-1): {filename} (shape: {df_temp.shape})")
                df_temp['source_file'] = filename
                df_list.append(df_temp)
            except Exception as e_iso:
                logging.error(f"嘗試使用 ISO-8859-1 編碼加載 '{filename}' 仍然失敗: {e_iso}")
        except Exception as e:
            # 捕獲其他可能的讀取錯誤
            logging.error(f"加載文件 '{filename}' 時發生錯誤: {e}")

    if not df_list:
        logging.error("未能成功加載任何 DataFrame。")
        return None

    # 合併所有 DataFrame
    try:
        # concat 會自動處理列不匹配的情況，缺失的列填充 NaN
        combined_df = pd.concat(df_list, ignore_index=True, sort=False)
        logging.info(f"成功合併 {len(df_list)} 個文件。合併後數據 shape: {combined_df.shape}")
        return combined_df
    except Exception as e:
        logging.error(f"合併 DataFrame 時發生錯誤: {e}")
        return None

def generate_missing_value_report(df, report_filename):
    """
    為 DataFrame 生成缺失值報告。

    Args:
        df (pandas.DataFrame): 需要分析的 DataFrame。
        report_filename (str): 保存報告的 CSV 文件名。

    Returns:
        pandas.DataFrame or None: 包含缺失值信息的 DataFrame，如果輸入無效則返回 None。
    """
    if df is None:
        logging.error("輸入的 DataFrame 為空，無法生成報告。")
        return None
    if df.empty:
        logging.warning("輸入的 DataFrame 為空，沒有數據可供分析。")
        return pd.DataFrame(columns=['ColumnName', 'MissingCount', 'MissingPercentage']) # 返回空報告結構

    logging.info("正在計算缺失值...")
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100

    # 創建報告 DataFrame
    report_df = pd.DataFrame({
        'ColumnName': df.columns,
        'MissingCount': missing_count,
        'MissingPercentage': missing_percentage
    })

    # 只保留包含缺失值的列，並按缺失百分比降序排列
    report_df = report_df[report_df['MissingCount'] > 0].sort_values(
        'MissingPercentage', ascending=False
    ).reset_index(drop=True)

    logging.info(f"報告生成完畢，共發現 {len(report_df)} 列存在缺失值。")

    # --- 輸出報告 ---
    print("\n" + "="*30 + " 缺失值報告 " + "="*30)
    if report_df.empty:
        print("恭喜！合併後的數據集中沒有發現任何缺失值。")
    else:
        # 使用 to_string() 確保打印所有行和列，而不是省略號
        print(report_df.to_string())
    print("="*70 + "\n")

    # 保存報告到 CSV
    try:
        report_df.to_csv(report_filename, index=False, encoding='utf-8-sig') # utf-8-sig 確保中文在 Excel 中正常顯示
        logging.info(f"缺失值報告已成功保存至 '{report_filename}'")
    except Exception as e:
        logging.error(f"保存報告到 CSV 文件 '{report_filename}' 時失敗: {e}")

    return report_df

# --- 主程序入口 ---
if __name__ == "__main__":
    logging.info("腳本啟動：加載所有 CSV 並生成缺失值報告。")

    # 1. 加載並合併所有 CSV 文件
    combined_dataframe = load_all_csvs_in_folder(DATA_FOLDER)

    # 2. 如果加載成功，則生成報告
    if combined_dataframe is not None:
        generate_missing_value_report(combined_dataframe, OUTPUT_REPORT_FILE)
    else:
        logging.error("由於數據加載/合併失敗，無法生成缺失值報告。")

    logging.info("腳本執行完畢。")