# feature_generator.py
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestRegressor # No longer needed here
# from sklearn.multioutput import MultiOutputRegressor # No longer needed here
from collections import Counter
import os

try: import config
except ModuleNotFoundError: exit("錯誤：無法找到 config.py。")
# try: import xgboost as xgb; XGB_INSTALLED=True # No longer needed here
# except ImportError: XGB_INSTALLED=False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 輔助函數 ---
# *** (calculate_rolling_features_team_specific 函數保持不變) ***
def calculate_rolling_features_team_specific(df, team_col, opponent_col, features_original, window, is_home):
    # ... (與上個版本相同) ...
    df_team_input = df.copy(); suffix = "_home" if is_home else "_away"; perspective_suffix = "H" if is_home else "A"; opponent_perspective_suffix = "A" if is_home else "H"
    required_cols = ['Date', 'HomeTeam', 'AwayTeam', team_col, 'MatchID'] + features_original
    if not all(col in df_team_input.columns for col in required_cols if col is not None): missing_req = [col for col in required_cols if col not in df_team_input.columns and col is not None]; logging.error(f"Rolling: 缺少列: {missing_req}"); return pd.DataFrame({'MatchID': df['MatchID'].unique()}) if 'MatchID' in df.columns else pd.DataFrame(), []
    df_team = df_team_input[df_team_input[team_col].notna()].copy();
    if df_team.empty: logging.warning(f"Rolling: 無效隊名數據 for {team_col}, is_home={is_home}."); return pd.DataFrame({'MatchID': df['MatchID'].unique()}) if 'MatchID' in df.columns else pd.DataFrame(), []
    if 'MatchID' not in df_team.columns:
        if all(c in df_team.columns for c in ['Date', 'HomeTeam', 'AwayTeam']):
            if not pd.api.types.is_datetime64_any_dtype(df_team['Date']): df_team['Date'] = pd.to_datetime(df_team['Date'])
            df_team['Date_str'] = df_team['Date'].dt.strftime('%Y-%m-%d'); df_team['MatchID'] = df_team['Date_str'] + '_' + df_team['HomeTeam'].astype(str) + '_' + df_team['AwayTeam'].astype(str); df_team.drop(columns=['Date_str'], inplace=True, errors='ignore')
        else: logging.error("無法創建 MatchID."); return df_team[['MatchID']].copy() if 'MatchID' in df_team.columns else pd.DataFrame(), []
    self_rename_map={f'FT{perspective_suffix}G':'GoalsScored',f'{perspective_suffix}S':'ShotsFor',f'{perspective_suffix}ST':'ShotsOnTargetFor',f'{perspective_suffix}C':'CornersFor',f'{perspective_suffix}F':'FoulsCommited',f'{perspective_suffix}Y':'YellowsFor',f'{perspective_suffix}R':'RedsFor',}
    opponent_rename_map={f'FT{opponent_perspective_suffix}G':'GoalsConceded',f'{opponent_perspective_suffix}S':'ShotsAgainst',f'{opponent_perspective_suffix}ST':'ShotsOnTargetAgainst',f'{opponent_perspective_suffix}C':'CornersAgainst',f'{opponent_perspective_suffix}F':'FoulsSuffered',f'{opponent_perspective_suffix}Y':'YellowsAgainst',f'{opponent_perspective_suffix}R':'RedsAgainst',}
    full_rename_map = {**self_rename_map, **opponent_rename_map}; rename_map_filtered = {k: v for k, v in full_rename_map.items() if k in df_team.columns}
    df_team.rename(columns=rename_map_filtered, inplace=True)
    team_features_to_roll = [v for k, v in rename_map_filtered.items() if k in features_original]
    generated_rolling_data = {}; df_team = df_team.sort_values(by=['Date']); grouped_by_team = df_team.groupby(team_col, observed=True, sort=False)
    for feature in team_features_to_roll:
        if feature in df_team.columns:
             roll_col_name = f'Avg_{feature}{suffix}_Rolling{window}'; logging.debug(f"計算: {roll_col_name}")
             try:
                  rolling_values = grouped_by_team[feature].transform(lambda x: x.rolling(window=window, min_periods=max(1, window//2)).mean().shift(1))
                  if isinstance(rolling_values, pd.DataFrame):
                       if rolling_values.shape[1] == 1: rolling_values = rolling_values.iloc[:, 0]
                       else: logging.error(f"Transform for '{feature}' 返回多列DF！跳過。"); continue
                  elif not isinstance(rolling_values, pd.Series): logging.error(f"Transform for '{feature}' 返回非預期類型: {type(rolling_values)}。跳過。"); continue
                  generated_rolling_data[roll_col_name] = rolling_values
             except Exception as e: logging.warning(f"計算列 '{feature}' ({suffix}) 滾動平均時出錯: {e}")
    new_col_names = list(generated_rolling_data.keys())
    if new_col_names: rolling_df = pd.DataFrame(generated_rolling_data, index=df_team.index); rolling_df['MatchID'] = df_team['MatchID']; logging.debug(f"函數 {suffix} 返回 {len(new_col_names)} 個滾動列。"); return rolling_df[['MatchID'] + new_col_names], new_col_names
    else: logging.debug(f"函數 {suffix} 未生成滾動列。"); return df_team[['MatchID']].copy() if 'MatchID' in df_team.columns else pd.DataFrame(columns=['MatchID']), []


# *** (calculate_h2h_features_enhanced 函數保持不變，包含 Freq 計算) ***
def calculate_h2h_features_enhanced(df):
    # ... (與上個版本相同，確保計算 Freq_1_1, Freq_1_0, Freq_0_0, High_Score_Freq) ...
    logging.info("正在計算增強版歷史交鋒特徵...")
    required_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'MatchID']
    h2h_cols_to_add = ['H2H_Avg_FTHG', 'H2H_Avg_FTAG', 'H2H_Avg_HTHG', 'H2H_Avg_HTAG', # 加入半場均值
                       'H2H_Score_Mode', 'H2H_Score_Freq_1_1', 'H2H_Score_Freq_1_0',
                       'H2H_Score_Freq_0_0', 'H2H_High_Score_Freq', # 加入高分頻率
                       'H2H_Home_Avg_FTHG', 'H2H_Away_Avg_FTAG', 'H2H_Home_DrawRatio']
    if not all(c in df.columns for c in required_cols):
        missing = [c for c in required_cols if c not in df.columns]; logging.error(f"H2H 缺少列: {missing}")
        for col in h2h_cols_to_add: df[col] = np.nan; return df, []

    df_h2h = df.sort_values('Date').copy()
    df_h2h['MatchupKey'] = df_h2h.apply(lambda row: tuple(sorted((row['HomeTeam'], row['AwayTeam']))), axis=1)
    df_h2h['ScoreStr'] = df_h2h['FTHG'].astype(int).astype(str) + '-' + df_h2h['FTAG'].astype(int).astype(str)
    df_h2h['TotalGoals'] = df_h2h['FTHG'] + df_h2h['FTAG'] # 計算總進球用於 High_Score_Freq

    def get_enhanced_h2h(row):
        ht, at, current_date, matchup_key = row['HomeTeam'], row['AwayTeam'], row['Date'], row['MatchupKey']
        results = { # 初始化
            'H2H_Avg_FTHG': config.H2H_FILL_AVG_GOALS_H, 'H2H_Avg_FTAG': config.H2H_FILL_AVG_GOALS_A,
            'H2H_Avg_HTHG': config.LEAGUE_MEAN_STATS.get('HTHG', 0), 'H2H_Avg_HTAG': config.LEAGUE_MEAN_STATS.get('HTAG', 0), # 半場填充
            'H2H_Score_Mode': config.H2H_FILL_MODE, 'H2H_Score_Freq_1_1': config.H2H_FILL_FREQ,
            'H2H_Score_Freq_1_0': config.H2H_FILL_FREQ, 'H2H_Score_Freq_0_0': config.H2H_FILL_FREQ,
            'H2H_High_Score_Freq': config.H2H_FILL_FREQ, 'H2H_Home_Avg_FTHG': config.H2H_FILL_AVG_GOALS_H,
            'H2H_Away_Avg_FTAG': config.H2H_FILL_AVG_GOALS_A, 'H2H_Home_DrawRatio': config.H2H_FILL_DRAW_RATIO
        }
        past_games = df_h2h[(df_h2h['MatchupKey'] == matchup_key) & (df_h2h['Date'] < current_date)]

        if len(past_games) >= config.H2H_MIN_GAMES_FOR_STATS:
            if all(c in past_games.columns for c in ['FTHG','FTAG','HTHG','HTAG','FTR','TotalGoals']): # 確保列存在
                ht_goals=pd.concat([past_games.loc[past_games['HomeTeam']==ht,'FTHG'], past_games.loc[past_games['AwayTeam']==ht,'FTAG']]); avg_hg=ht_goals.mean(); results['H2H_Avg_FTHG'] = avg_hg if pd.notna(avg_hg) else results['H2H_Avg_FTHG']
                at_goals=pd.concat([past_games.loc[past_games['HomeTeam']==at,'FTHG'], past_games.loc[past_games['AwayTeam']==at,'FTAG']]); avg_ag=at_goals.mean(); results['H2H_Avg_FTAG'] = avg_ag if pd.notna(avg_ag) else results['H2H_Avg_FTAG']
                ht_hthg=pd.concat([past_games.loc[past_games['HomeTeam']==ht,'HTHG'], past_games.loc[past_games['AwayTeam']==ht,'HTAG']]); avg_hthg=ht_hthg.mean(); results['H2H_Avg_HTHG'] = avg_hthg if pd.notna(avg_hthg) else results['H2H_Avg_HTHG']
                at_htag=pd.concat([past_games.loc[past_games['HomeTeam']==at,'HTHG'], past_games.loc[past_games['AwayTeam']==at,'HTAG']]); avg_htag=at_htag.mean(); results['H2H_Avg_HTAG'] = avg_htag if pd.notna(avg_htag) else results['H2H_Avg_HTAG']
                score_counts=Counter(past_games['ScoreStr']); mode_score = score_counts.most_common(1)[0][0] if score_counts else config.H2H_FILL_MODE; results['H2H_Score_Mode']=mode_score; total_games=len(past_games)
                results['H2H_Score_Freq_1_1']=score_counts.get('1-1',0)/total_games; results['H2H_Score_Freq_1_0']=score_counts.get('1-0',0)/total_games; results['H2H_Score_Freq_0_0']=score_counts.get('0-0',0)/total_games
                results['H2H_High_Score_Freq'] = (past_games['TotalGoals'] >= 4).mean() # 計算高分頻率
                ht_home_past=past_games[past_games['HomeTeam']==ht]; avg_hthg_home = ht_home_past['FTHG'].mean() if not ht_home_past.empty else np.nan; results['H2H_Home_Avg_FTHG'] = avg_hthg_home if pd.notna(avg_hthg_home) else results['H2H_Home_Avg_FTHG']
                at_away_past=past_games[past_games['AwayTeam']==at]; avg_atag_away = at_away_past['FTAG'].mean() if not at_away_past.empty else np.nan; results['H2H_Away_Avg_FTAG'] = avg_atag_away if pd.notna(avg_atag_away) else results['H2H_Away_Avg_FTAG']
                home_draws=(ht_home_past['FTR']=='D').sum(); results['H2H_Home_DrawRatio'] = home_draws / len(ht_home_past) if not ht_home_past.empty else results['H2H_Home_DrawRatio']
            else: logging.warning(f"H2H 計算 for {ht} vs {at} 缺少基礎列。")
        # 不需要 else，因為默認值已設置
        return pd.Series(results)

    h2h_results = df_h2h.apply(get_enhanced_h2h, axis=1)
    df_h2h[h2h_results.columns] = h2h_results
    df_h2h.drop(columns=['MatchupKey', 'ScoreStr', 'TotalGoals'], inplace=True, errors='ignore')

    h2h_features_names = h2h_results.columns.tolist()
    logging.info(f"增強版 H2H 特徵計算完成: {h2h_features_names}")
    return df_h2h, h2h_features_names


# *** (calculate_long_term_stats 函數保持不變) ***
def calculate_long_term_stats(df, team_col, features, min_periods, suffix):
    # ... (與上個版本相同) ...
    logging.info(f"計算長期統計 for {team_col} ({suffix})...")
    required_lt_cols = ['Date', team_col, 'MatchID'] + features
    if not all(c in df.columns for c in required_lt_cols): missing = [c for c in required_lt_cols if c not in df.columns]; logging.error(f"長期統計缺少列 for {team_col}: {missing}"); return pd.DataFrame({'MatchID': df['MatchID'].unique()}) if 'MatchID' in df.columns else pd.DataFrame()
    df_lt = df.sort_values('Date').copy(); grouped = df_lt.groupby(team_col, observed=True); long_term_stats_df = pd.DataFrame(index=df_lt.index); new_col_names = []
    for feature in features:
        if feature in df_lt.columns:
             new_col_name = f"{suffix}_Avg_{feature}_Long"; new_col_names.append(new_col_name)
             try: lt_stat = grouped[feature].transform(lambda x: x.expanding(min_periods=min_periods).mean().shift(1)); long_term_stats_df[new_col_name] = lt_stat
             except Exception as e: logging.warning(f"計算長期 {feature} ({suffix}) 失敗: {e}"); long_term_stats_df[new_col_name] = np.nan
    if not long_term_stats_df.empty: long_term_stats_df['MatchID'] = df_lt['MatchID']; return long_term_stats_df
    else: return pd.DataFrame({'MatchID': df_lt['MatchID'].unique()}) if 'MatchID' in df_lt.columns else pd.DataFrame()


# *** (feature_selection_after_engineering 函數現在已註釋掉) ***
# def feature_selection_after_engineering(df, features_to_select_from, targets, method='xgboost', corr_threshold=0.8, n_features=30):
#     # ... (與上個版本相同) ...
#     logging.info(f"--- 開始工程後特徵篩選 (方法: {method}) ---")
#     if not features_to_select_from: logging.warning("無特徵可篩選。"); return []
#     if not all(t in df.columns for t in targets): logging.error(f"目標列 {targets} 不在。"); return []
#     features_present = [f for f in features_to_select_from if f in df.columns]
#     if not features_present: logging.error("提供的特徵均不存在。"); return []
#     X = df[features_present].copy(); y = df[targets].copy()
#     X = X.replace([np.inf, -np.inf], np.nan); median_values = X.median()
#     nan_medians = median_values[median_values.isna()].index.tolist()
#     if nan_medians: median_values[nan_medians] = 0
#     X = X.fillna(median_values);
#     if X.isnull().sum().sum() > 0: X = X.fillna(0)
#     try: # 共線性移除
#         corr_matrix = X.corr().abs(); upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
#         to_drop_corr = [column for column in upper_tri.columns if any(upper_tri[column] > corr_threshold)]
#         to_drop_corr_present = [col for col in to_drop_corr if col in X.columns]; X_no_corr = X.drop(columns=to_drop_corr_present)
#         removed_count = len(to_drop_corr_present); logging.info(f"移除共線性特徵 ({removed_count}個)。")
#         remaining_features = X_no_corr.columns.tolist()
#     except Exception as e_corr: logging.error(f"移除共線性時出錯: {e_corr}"); remaining_features = features_present
#     if not remaining_features: logging.error("共線性移除後無剩餘特徵！"); return []
#     logging.info(f"使用 {method} 選擇 Top {n_features} 個特徵...")
#     try: y_aligned = y.loc[X_no_corr.index]
#     except KeyError: logging.error("無法對齊 y 索引。"); return []
#     if X_no_corr.isnull().sum().sum() > 0 or np.isinf(X_no_corr.values).any(): logging.warning("X_no_corr 在模型選擇前仍有 NaN/Inf，填充0。"); X_no_corr = X_no_corr.replace([np.inf,-np.inf],np.nan).fillna(0)
#     selected_features_model = []
#     model_instance = None
#     try: # 模型選擇
#         if method.lower() == 'xgboost' and XGB_INSTALLED: model_instance = xgb.XGBRegressor(objective='reg:squarederror', random_state=config.RANDOM_SEED, n_jobs=-1)
#         elif method.lower() == 'randomforest': model_instance = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=config.RANDOM_SEED, n_jobs=-1)
#         else:
#              if XGB_INSTALLED: model_instance = xgb.XGBRegressor(objective='reg:squarederror', random_state=config.RANDOM_SEED, n_jobs=-1)
#              else: model_instance = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=config.RANDOM_SEED, n_jobs=-1)
#              logging.warning(f"使用回退方法 {type(model_instance).__name__} 進行特徵選擇。")
#         multi_model = MultiOutputRegressor(model_instance); multi_model.fit(X_no_corr, y_aligned)
#         importances = np.mean([est.feature_importances_ for est in multi_model.estimators_], axis=0)
#         importance_series = pd.Series(importances, index=remaining_features).sort_values(ascending=False)
#         selected_features_model = importance_series.head(n_features).index.tolist()
#     except ValueError as ve: logging.error(f"訓練模型獲取重要性時發生 ValueError: {ve}"); selected_features_model = remaining_features[:n_features]
#     except Exception as e_select: logging.error(f"使用 {method} 選擇特徵時出錯: {e_select}"); selected_features_model = remaining_features[:n_features]
#     logging.info(f"最終選定的 {len(selected_features_model)} 個特徵:"); logging.info(f"{selected_features_model}")
#     return selected_features_model


# --- 主函數：generate_and_select_features (移除篩選步驟) ---
def generate_and_select_features(df_cleaned, impute_cols=None):
    """執行特徵工程 - 最終計劃版 (無篩選)"""
    logging.info("--- 開始特徵工程流程 (最終計劃 - 無篩選) ---")
    if df_cleaned is None or df_cleaned.empty: logging.error("輸入 df_cleaned 為空"); return None, None

    # === 日期處理 ===
    if 'Date' in df_cleaned.columns:
        logging.info("確保 'Date' 列格式正確...")
        df_eng = df_cleaned.copy();
        try: # 多格式解析 + 移除 NaT
            df_eng['parsed_date']=pd.NaT; temp_parsed_round1=pd.to_datetime(df_eng['Date'], format='%d/%m/%Y', errors='coerce'); df_eng['parsed_date']=temp_parsed_round1
            nat_mask_after_round1=df_eng['parsed_date'].isna();
            if nat_mask_after_round1.any(): dates_to_retry=df_eng.loc[nat_mask_after_round1,'Date']; temp_parsed_round2=pd.to_datetime(dates_to_retry, format='%d/%m/%y', errors='coerce'); df_eng.loc[nat_mask_after_round1,'parsed_date']=temp_parsed_round2
            # 嘗試 ISO 格式
            nat_mask_after_round2=df_eng['parsed_date'].isna();
            if nat_mask_after_round2.any(): dates_to_retry_iso=df_eng.loc[nat_mask_after_round2,'Date']; temp_parsed_round3=pd.to_datetime(dates_to_retry_iso, format='%Y-%m-%d', errors='coerce'); df_eng.loc[nat_mask_after_round2,'parsed_date']=temp_parsed_round3
            final_nat_mask=df_eng['parsed_date'].isnull();
            if final_nat_mask.any(): logging.warning(f"日期處理發現 {final_nat_mask.sum()} 個 NaT，移除。"); df_eng.dropna(subset=['parsed_date'], inplace=True)
            df_eng['Date']=df_eng['parsed_date']; df_eng.drop(columns=['parsed_date'], inplace=True, errors='ignore')
            if df_eng.empty or not pd.api.types.is_datetime64_any_dtype(df_eng['Date']): raise ValueError("日期處理後無有效日期")
            logging.info("'Date' 列已確保為 datetime。")
        except Exception as e_date_fg: logging.error(f"處理日期時失敗: {e_date_fg}"); return None, None
    else: logging.error("缺少 'Date' 列！"); return None, None
    if df_eng.empty: logging.error("日期處理後數據為空！"); return None, None

    # --- MatchID ---
    if 'MatchID' not in df_eng.columns:
         if all(c in df_eng.columns for c in ['HomeTeam', 'AwayTeam']):
             logging.warning("創建 MatchID..."); df_eng['Date_str']=df_eng['Date'].dt.strftime('%Y-%m-%d'); df_eng['MatchID']=df_eng['Date_str']+'_'+df_eng['HomeTeam'].astype(str)+'_'+df_eng['AwayTeam'].astype(str); df_eng.drop(columns=['Date_str'], inplace=True, errors='ignore')
         else: logging.error("無法創建 MatchID。"); return None, None

    # --- 條件填充 ---
    if impute_cols:
        logging.info(f"對列 {impute_cols} 執行填充 '{config.IMPUTATION_STRATEGY_MEDIUM_MISSING}'...")
        league_means = {}; global_medians = {} # 計算填充值
        if config.IMPUTATION_STRATEGY_MEDIUM_MISSING == 'league_mean':
             for col in impute_cols:
                  if col in df_eng.columns: league_means[col] = df_eng[col].mean()
        elif config.IMPUTATION_STRATEGY_MEDIUM_MISSING == 'median':
             for col in impute_cols:
                  if col in df_eng.columns: global_medians[col] = df_eng[col].median()

        for col in impute_cols:
            if col in df_eng.columns and df_eng[col].isnull().any():
                fill_value = np.nan; strategy = config.IMPUTATION_STRATEGY_MEDIUM_MISSING
                if strategy == 'league_mean': fill_value = league_means.get(col, 0)
                elif strategy == 'median': fill_value = global_medians.get(col, 0)
                elif strategy == 'zero': fill_value = 0
                else: logging.warning(f"未知填充策略 for {col}，用 0。"); fill_value = 0
                if pd.isna(fill_value): fill_value = 0 # 最後保障
                df_eng[col] = df_eng[col].fillna(fill_value); logging.info(f"填充 '{col}' with {fill_value:.2f}。")
            elif col not in df_eng.columns: logging.warning(f"請求填充的列 '{col}' 不存在。")

    # --- 滾動特徵 ---
    all_rolling_features_names = []; features_present = [f for f in config.FEATURES_FOR_ROLLING if f in df_eng.columns]
    logging.info(f"計算滾動特徵 for: {features_present}")
    df_home_rolled_part, home_rolling_names = calculate_rolling_features_team_specific(df_eng.copy(), 'HomeTeam', 'AwayTeam', features_present, config.ROLLING_WINDOW_SIZE, is_home=True)
    all_rolling_features_names.extend(home_rolling_names)
    df_away_rolled_part, away_rolling_names = calculate_rolling_features_team_specific(df_eng.copy(), 'AwayTeam', 'HomeTeam', features_present, config.ROLLING_WINDOW_SIZE, is_home=False)
    all_rolling_features_names.extend(away_rolling_names)
    if not df_home_rolled_part.empty and 'MatchID' in df_home_rolled_part.columns: df_eng = pd.merge(df_eng, df_home_rolled_part, on='MatchID', how='left', suffixes=('', '_h_dup'))
    if not df_away_rolled_part.empty and 'MatchID' in df_away_rolled_part.columns: df_eng = pd.merge(df_eng, df_away_rolled_part, on='MatchID', how='left', suffixes=('', '_a_dup'))
    dup_cols = [col for col in df_eng.columns if '_dup' in col];
    if dup_cols: logging.warning(f"合併滾動特徵產生重複列: {dup_cols}"); df_eng.drop(columns=dup_cols, inplace=True, errors='ignore')
    logging.info(f"滾動特徵完成，維度: {df_eng.shape}")

    # --- H2H 特徵 (包含新 Freq) ---
    df_eng, h2h_features_names_new = calculate_h2h_features_enhanced(df_eng)
    if 'H2H_Score_Mode' in h2h_features_names_new: # 如果 calculate_h2h 返回了未編碼的 Mode
         if 'H2H_Score_Mode' in df_eng.columns:
              logging.info("對 H2H_Score_Mode 進行編碼..."); score_mode_map=config.score_mode_map; default_mode_code=0
              df_eng['H2H_Score_Mode_Encoded'] = df_eng['H2H_Score_Mode'].map(score_mode_map).fillna(default_mode_code).astype(int)
              h2h_features_names_new = [f for f in h2h_features_names_new if f!='H2H_Score_Mode'] + ['H2H_Score_Mode_Encoded']
              df_eng.drop(columns=['H2H_Score_Mode'], inplace=True, errors='ignore')
         else: # 如果返回的列表中有但 DataFrame 中沒有，從列表中移除
              h2h_features_names_new = [f for f in h2h_features_names_new if f != 'H2H_Score_Mode']

    # --- 長期主客場特徵 ---
    logging.info("計算長期主客場特徵...")
    long_term_features_names = []
    lt_features_to_calc = ['FTHG','FTAG','HY','AY','HC','AC','HST','AST'] # 計劃中需要的
    lt_features_present = [f for f in lt_features_to_calc if f in df_eng.columns]
    min_games_long = config.LONG_TERM_STATS_MIN_GAMES
    # 主隊
    home_features_lt = [f for f in ['FTHG','FTAG','HY','HC','AC','HST','AST'] if f in lt_features_present]
    if home_features_lt:
         home_stats_long_df = calculate_long_term_stats(df_eng.copy(), 'HomeTeam', home_features_lt, min_games_long, "Home")
         if not home_stats_long_df.empty and 'MatchID' in home_stats_long_df.columns: df_eng = pd.merge(df_eng, home_stats_long_df, on='MatchID', how='left'); long_term_features_names.extend([c for c in home_stats_long_df.columns if c!='MatchID'])
         rename_lt_home = {'Home_Avg_FTHG_Long': 'Home_Avg_FTHG_Long', 'Home_Avg_FTAG_Long': 'Home_Avg_FTAG_Conceded_Long', 'Home_Avg_HY_Long': 'Home_Avg_HY_Long', 'Home_Avg_HC_Long':'Home_Avg_HC_Long', 'Home_Avg_AC_Long':'Home_Avg_AC_Long', 'Home_Avg_HST_Long':'Home_Avg_HST_Long', 'Home_Avg_AST_Long':'Home_Avg_AST_Long'} # 添加重命名
         df_eng.rename(columns=rename_lt_home, inplace=True); long_term_features_names = [rename_lt_home.get(f, f) for f in long_term_features_names]
         if 'Home_Avg_HC_Long' in df_eng.columns and 'Home_Avg_AC_Long' in df_eng.columns: df_eng['Home_Avg_HC_minus_AC_Long'] = df_eng['Home_Avg_HC_Long'] - df_eng['Home_Avg_AC_Long']; long_term_features_names.append('Home_Avg_HC_minus_AC_Long')
         if 'Home_Avg_HST_Long' in df_eng.columns and 'Home_Avg_AST_Long' in df_eng.columns: df_eng['Home_Avg_HST_minus_AST_Long'] = df_eng['Home_Avg_HST_Long'] - df_eng['Home_Avg_AST_Long']; long_term_features_names.append('Home_Avg_HST_minus_AST_Long')
    # 客隊
    away_features_lt = [f for f in ['FTAG','FTHG','AY','AST'] if f in lt_features_present] # 只計算計劃中的
    if away_features_lt:
         away_stats_long_df = calculate_long_term_stats(df_eng.copy(), 'AwayTeam', away_features_lt, min_games_long, "Away")
         if not away_stats_long_df.empty and 'MatchID' in away_stats_long_df.columns: df_eng = pd.merge(df_eng, away_stats_long_df, on='MatchID', how='left'); long_term_features_names.extend([c for c in away_stats_long_df.columns if c!='MatchID'])
         rename_lt_away = {'Away_Avg_FTAG_Long': 'Away_Avg_FTAG_Long', 'Away_Avg_FTHG_Long': 'Away_Avg_FTHG_Conceded_Long', 'Away_Avg_AY_Long': 'Away_Avg_AY_Long', 'Away_Avg_AST_Long': 'Away_Avg_AST_Long'}
         df_eng.rename(columns=rename_lt_away, inplace=True); long_term_features_names = [rename_lt_away.get(f, f) for f in long_term_features_names]

    # --- 其他衍生特徵 ---
    derived_features_list = []
    if 'HY' in df_eng.columns and 'AY' in df_eng.columns: df_eng['HY_plus_AY'] = df_eng['HY'] + df_eng['AY']; derived_features_list.append('HY_plus_AY')
    # ... (添加其他計劃中的衍生特徵計算：Flat_Draw_Prob, Intensity, HT Diff/Total, ShotEff etc.) ...
    # 示例：Flat_Draw_Prob
    if 'B365D' in df_eng.columns: # Use odds directly if available
        df_eng['Flat_Draw_Prob'] = (1.0 / df_eng['B365D']).fillna(1.0/3.5)
        derived_features_list.append('Flat_Draw_Prob')
    elif 'IWD' in df_eng.columns: # Fallback
        df_eng['Flat_Draw_Prob'] = (1.0 / df_eng['IWD']).fillna(1.0/3.5)
        derived_features_list.append('Flat_Draw_Prob')
    # 示例：ShotEff
    if 'HST' in df_eng.columns and 'HS' in df_eng.columns and df_eng['HS'].notna().any():
        with np.errstate(divide='ignore',invalid='ignore'): temp_eff=df_eng['HST']/df_eng['HS']; df_eng['HomeShotEff']=temp_eff.replace([np.inf,-np.inf],np.nan); derived_features_list.append('HomeShotEff')
    if 'AST' in df_eng.columns and 'AS' in df_eng.columns and df_eng['AS'].notna().any():
        with np.errstate(divide='ignore',invalid='ignore'): temp_eff=df_eng['AST']/df_eng['AS']; df_eng['AwayShotEff']=temp_eff.replace([np.inf,-np.inf],np.nan); derived_features_list.append('AwayShotEff')


    # --- 合併所有潛在特徵名稱 ---
    base_features = [col for col in df_cleaned.columns if col not in config.TARGET_COLS + ['Date', 'HomeTeam', 'AwayTeam', 'FTR', 'HTR', 'source_file', 'MatchID']]
    numeric_base_features = []; categorical_base_features = []
    for col in base_features:
        if col in df_eng.columns and pd.api.types.is_numeric_dtype(df_eng[col]): numeric_base_features.append(col)
        elif col == 'Referee': categorical_base_features.append(col)
    encoded_categorical_features = []
    if 'Referee' in categorical_base_features and 'Referee' in df_eng.columns:
         le = LabelEncoder(); df_eng['Referee_coded'] = le.fit_transform(df_eng['Referee'].astype(str).fillna('Unknown'))
         if 'Referee' in df_eng.columns: df_eng.drop(columns=['Referee'], inplace=True, errors='ignore'); encoded_categorical_features.append('Referee_coded')

    all_potential_feature_names = list(set(numeric_base_features + encoded_categorical_features + all_rolling_features_names + h2h_features_names_new + long_term_features_names + derived_features_list))
    all_potential_feature_names = sorted([col for col in all_potential_feature_names if col in df_eng.columns])
    logging.info(f"總共生成 {len(all_potential_feature_names)} 個潛在特徵。")


    # --- 處理 NaN ---
    logging.info("處理所有數值特徵的 NaN...")
    # *** 處理所有潛在的數值特徵 ***
    numeric_potential_features = [f for f in all_potential_feature_names if f in df_eng.columns and pd.api.types.is_numeric_dtype(df_eng[f])]
    if numeric_potential_features:
        df_to_fill = df_eng[numeric_potential_features].copy().replace([np.inf, -np.inf], np.nan)
        median_values = df_to_fill.median(); nan_medians = median_values[median_values.isna()].index.tolist()
        if nan_medians: logging.warning(f"中位數為 NaN，填充0: {nan_medians}"); median_values[nan_medians] = 0
        df_eng[numeric_potential_features] = df_to_fill.fillna(median_values)
        if df_eng[numeric_potential_features].isnull().sum().sum() > 0:
             cols_still_nan = df_eng[numeric_potential_features].isnull().sum()[lambda x: x > 0].index.tolist()
             logging.warning(f"填充後仍有 NaN，強制用 0: {cols_still_nan}"); df_eng[cols_still_nan] = df_eng[cols_still_nan].fillna(0)
        if df_eng[numeric_potential_features].isnull().sum().sum() == 0: logging.info("數值特徵 NaN 已填充。")
        else: logging.error("!!! 填充後仍有 NaN !!!"); return None, None
    else: logging.warning("無數值特徵需填充 NaN。")


    # --- 特徵篩選 (已移除) ---
    # logging.info("跳過特徵篩選步驟。")
    # selected_feature_names = all_potential_feature_names # 使用所有生成的特徵


    # --- 準備最終輸出 ---
    # *** 確保所有必要的列都包括在內 ***
    essential_cols = config.TARGET_COLS + ['Date', 'HomeTeam', 'AwayTeam', 'MatchID', 'FTR'] # 基本列
    # 不需要 odds_cols_to_keep，因為 numeric_base_features 已經包含了它們 (如果它們是數字類型)
    # 如果有些賠率列不是數字，需要確保它們也被包含

    # *** 使用 all_potential_feature_names 作為最終的特徵集 ***
    final_feature_names = all_potential_feature_names
    final_columns = list(set(essential_cols + final_feature_names)) # 合併並去重
    final_columns_present = [col for col in final_columns if col in df_eng.columns]
    missing_final_cols = set(final_columns) - set(final_columns_present)
    if missing_final_cols: logging.warning(f"最終輸出缺少列: {missing_final_cols}")

    df_output = df_eng[final_columns_present].copy()

    logging.info(f"--- 特徵工程完成 (無篩選) ---")
    logging.info(f"最終數據維度 (用於建模): {df_output.shape}")
    logging.info(f"使用的特徵數量: {len(final_feature_names)}")

    # *** 返回包含所有特徵的 DataFrame 和所有特徵的列表 ***
    return df_output, final_feature_names

# --- 測試代碼 ---
if __name__ == '__main__':
     pass