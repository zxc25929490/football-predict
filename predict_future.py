# predict_future.py (最終模擬版 v2 - 完整文件)
import pandas as pd
import numpy as np
import joblib
import os
import logging
from itertools import product
from collections import Counter
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.frame")
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.core.series")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice") # 忽略空切片均值警告

try: import config
except ModuleNotFoundError: exit("錯誤：無法找到 config.py。")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 加載器 (保持不變) ---
def load_prediction_assets(model_base_name, output_folder, optimized=True):
    model_file_suffix = "_opt" if optimized else "_base"; logging.info(f"嘗試加載模型 '{model_base_name}' (後綴: {model_file_suffix})...")
    model_fthg_path = os.path.join(output_folder, f'{model_base_name}_FTHG{model_file_suffix}_model.joblib'); model_ftag_path = os.path.join(output_folder, f'{model_base_name}_FTAG{model_file_suffix}_model.joblib'); features_path = os.path.join(output_folder, f'{model_base_name}_features.joblib')
    model_pkg = {}; features = None; model_fthg_loaded = False; model_ftag_loaded = False
    if os.path.exists(model_fthg_path):
        try: model_pkg['FTHG_model'] = joblib.load(model_fthg_path); model_fthg_loaded = True;
        except Exception as e: logging.error(f"加載 FTHG 失敗: {e}")
    else: logging.warning(f"未找到 FTHG 模型: {model_fthg_path}")
    if os.path.exists(model_ftag_path):
        try: model_pkg['FTAG_model'] = joblib.load(model_ftag_path); model_ftag_loaded = True;
        except Exception as e: logging.error(f"加載 FTAG 失敗: {e}")
    else: logging.warning(f"未找到 FTAG 模型: {model_ftag_path}")
    if not model_fthg_loaded or not model_ftag_loaded: logging.error("未能加載完整模型組件。"); return None, None, None
    if os.path.exists(features_path):
        try: features = joblib.load(features_path);
        except Exception as e: logging.error(f"加載特徵失敗: {e}"); return None, None, None
    else: logging.error(f"未找到特徵文件: {features_path}"); return None, None, None
    logging.info(f"成功加載模型 '{model_base_name}' (後綴: {model_file_suffix}) 和 {len(features)} 特徵。")
    return model_pkg, features, None

def load_historical_data(data_path):
    if not os.path.exists(data_path): logging.error(f"文件未找到: {data_path}"); return None
    try:
        df_orig = pd.read_csv(data_path, low_memory=False);
        if 'Date' not in df_orig.columns: logging.error("缺少 'Date' 列。"); return None
        df = df_orig.copy(); logging.info("處理歷史數據日期列...")
        parsed_dates = pd.Series(pd.NaT, index=df.index); date_formats_to_try = ['%d/%m/%Y', '%d/%m/%y', '%Y-%m-%d']
        remaining_mask = pd.Series(True, index=df.index)
        for fmt in date_formats_to_try:
            if not remaining_mask.any(): break; logging.debug(f"嘗試格式: {fmt}...")
            current_parse = pd.to_datetime(df.loc[remaining_mask, 'Date'].astype(str), format=fmt, errors='coerce') # 確保是字符串
            parsed_dates.update(current_parse[current_parse.notna()]); remaining_mask = parsed_dates.isna()
        if remaining_mask.any(): logging.warning(f"{remaining_mask.sum()} 行未能匹配指定格式，嘗試自動推斷..."); auto_parsed = pd.to_datetime(df.loc[remaining_mask, 'Date'], errors='coerce', dayfirst=True, infer_datetime_format=True); parsed_dates.update(auto_parsed[auto_parsed.notna()])
        final_nat_mask = parsed_dates.isna(); final_nat_count = final_nat_mask.sum()
        if final_nat_count > 0: logging.warning(f"發現 {final_nat_count} 個 NaT 日期，移除。"); df = df[~final_nat_mask]; parsed_dates = parsed_dates[~final_nat_mask]
        df['Date'] = parsed_dates
        if df.empty or not pd.api.types.is_datetime64_any_dtype(df['Date']) or df['Date'].isnull().any(): logging.error("歷史數據日期處理後無效。"); return None
        logging.info(f"成功加載並處理歷史數據，維度: {df.shape}")
        # 預計算全局均值/中位數
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        df.attrs['global_means'] = df[numeric_cols].mean().to_dict()
        df.attrs['global_medians'] = df[numeric_cols].median().fillna(0).to_dict() # 填充中位數 NaN
        return df
    except Exception as e: logging.error(f"加載歷史數據時出錯: {e}"); return None


# --- 核心：模擬特徵函數 (最終計劃版) ---
def simulate_features_for_prediction(home_team, away_team, match_date, odds, historical_df, features_list):
    """為單場未來比賽基於歷史數據模擬生成所需特徵 - 最終計劃版 - 修正 NameError v4"""
    logging.info(f"開始為 {home_team} vs {away_team} ({match_date}) 模擬特徵 (純歷史)...")
    simulated_features = pd.Series(index=features_list, dtype=float)
    calculated_values = {}

    try: match_date_dt = pd.to_datetime(match_date, dayfirst=True) # Assume DD/MM/YYYY or DD/MM/YY for input consistency
    except Exception as e_date:
        try: match_date_dt = pd.to_datetime(match_date) # Try default parser
        except Exception as e_date2:
            logging.error(f"無法解析日期 '{match_date}': {e_date} / {e_date2}"); return None

    if historical_df is None or historical_df.empty: logging.error("歷史數據為空。"); return None
    hist_before_match = historical_df[historical_df['Date'] < match_date_dt].copy()
    if hist_before_match.empty: logging.warning(f"無 {match_date_dt} 之前的歷史數據。")
    global_medians = historical_df.attrs.get('global_medians', {})
    global_means = historical_df.attrs.get('global_means', {})

    # --- 1. 直接可用的特徵 (賠率, 日期相關) ---
    logging.debug("處理直接可用特徵...")
    # Handle Odds and Probabilities (including potential NaNs)
    b365h = odds.get('B365H', np.nan)
    b365d = odds.get('B365D', np.nan)
    b365a = odds.get('B365A', np.nan)
    # ** Crucial Check: Require B365D and B365A for basic probability derivation **
    if pd.isna(b365d) or pd.isna(b365a):
        logging.warning(f"缺少 B365D ({b365d}) 或 B365A ({b365a}) 賠率，無法計算基礎概率。")
        # Decide how to handle: return None? Or proceed with defaults?
        # Let's proceed with defaults if configured, otherwise return None
        if not config.FILL_PROB_WITH_DEFAULT:
             logging.error("無法繼續，因為 FILL_PROB_WITH_DEFAULT is False。")
             return None
        else:
             logging.warning("將使用默認概率填充。")

    # Calculate probabilities, handle division by zero or NaN odds
    prob_h = 1.0 / b365h if pd.notna(b365h) and b365h > 0 else np.nan
    prob_d = 1.0 / b365d if pd.notna(b365d) and b365d > 0 else np.nan
    prob_a = 1.0 / b365a if pd.notna(b365a) and b365a > 0 else np.nan

    # Fill missing probabilities if needed
    if pd.isna(prob_h) and config.FILL_PROB_WITH_DEFAULT: prob_h = config.DEFAULT_PROB_H; logging.debug("填充 Prob_H with default")
    if pd.isna(prob_d) and config.FILL_PROB_WITH_DEFAULT: prob_d = config.DEFAULT_PROB_D; logging.debug("填充 Prob_D with default")
    if pd.isna(prob_a) and config.FILL_PROB_WITH_DEFAULT: prob_a = config.DEFAULT_PROB_A; logging.debug("填充 Prob_A with default")

    # Store calculated or default odds and probabilities
    calculated_values['B365H'] = b365h if pd.notna(b365h) else (1.0/config.DEFAULT_PROB_H if config.FILL_PROB_WITH_DEFAULT else np.nan)
    calculated_values['B365D'] = b365d if pd.notna(b365d) else (1.0/config.DEFAULT_PROB_D if config.FILL_PROB_WITH_DEFAULT else np.nan)
    calculated_values['B365A'] = b365a if pd.notna(b365a) else (1.0/config.DEFAULT_PROB_A if config.FILL_PROB_WITH_DEFAULT else np.nan)
    calculated_values['B365H_Prob'] = prob_h
    calculated_values['B365D_Prob'] = prob_d
    calculated_values['B365A_Prob'] = prob_a

    # Calculate derived odds/prob features (handle potential NaNs)
    calculated_values['B365_HP_minus_DP'] = prob_h - prob_d if pd.notna(prob_h) and pd.notna(prob_d) else np.nan
    calculated_values['B365_DP_minus_AP'] = prob_d - prob_a if pd.notna(prob_d) and pd.notna(prob_a) else np.nan
    calculated_values['B365_AD_Ratio'] = (calculated_values['B365A'] / calculated_values['B365D']) if pd.notna(calculated_values.get('B365A')) and pd.notna(calculated_values.get('B365D')) and calculated_values.get('B365D', 0) > 0 else np.nan
    # Implied total goals needs valid probabilities
    p_h = calculated_values.get('B365H_Prob', 0); p_d = calculated_values.get('B365D_Prob', 0); p_a = calculated_values.get('B365A_Prob', 0)
    if pd.notna(p_h) and pd.notna(p_d) and pd.notna(p_a):
         calculated_values['B365_Implied_Total_Goals'] = (p_h + p_d + p_a) * 2.7 # Approximation factor
    else: calculated_values['B365_Implied_Total_Goals'] = np.nan
    calculated_values['B365_Strength_Diff'] = p_a - p_h if pd.notna(p_a) and pd.notna(p_h) else np.nan

    # Prob Over 2.5 (example using historical mean if B365>2.5 column exists)
    if 'B365>2.5' in historical_df.columns:
        # Attempt to find historical average odds for over 2.5 for these teams
        home_over_odds = hist_before_match.loc[hist_before_match['HomeTeam'] == home_team, 'B365>2.5'].mean()
        away_over_odds = hist_before_match.loc[hist_before_match['AwayTeam'] == away_team, 'B365>2.5'].mean()
        # Combine or average the odds (simple average here)
        avg_over_odds = pd.Series([home_over_odds, away_over_odds]).mean()
        calculated_values['Prob_Over_2_5'] = 1.0 / avg_over_odds if pd.notna(avg_over_odds) and avg_over_odds > 0 else np.nan
    else:
        calculated_values['Prob_Over_2_5'] = np.nan # Or use a global default if available

    # Date features
    calculated_values['Month'] = match_date_dt.month
    calculated_values['DayOfWeek'] = match_date_dt.dayofweek
    start_month = 8 # Assuming season starts roughly in August
    calculated_values['SeasonProgress'] = ((match_date_dt.month - start_month + 12) % 12) / 12.0
    calculated_values['Referee_coded'] = 0 # Default/Unknown if not available prematch

    # --- 2. 準備歷史數據子集 ---
    home_hist_recent = hist_before_match[hist_before_match['HomeTeam'] == home_team].sort_values('Date', ascending=False).head(config.ROLLING_WINDOW_SIZE)
    away_hist_recent = hist_before_match[hist_before_match['AwayTeam'] == away_team].sort_values('Date', ascending=False).head(config.ROLLING_WINDOW_SIZE)
    home_hist_long = hist_before_match[hist_before_match['HomeTeam'] == home_team]
    away_hist_long = hist_before_match[hist_before_match['AwayTeam'] == away_team]
    h2h_hist_cond = (((hist_before_match['HomeTeam'] == home_team) & (hist_before_match['AwayTeam'] == away_team)) |
                     ((hist_before_match['HomeTeam'] == away_team) & (hist_before_match['AwayTeam'] == home_team)))
    h2h_hist = hist_before_match[h2h_hist_cond].copy().sort_values('Date', ascending=False) # Sort for potential recency weighting later
    num_h2h_games = len(h2h_hist)
    min_games_long = config.LONG_TERM_STATS_MIN_GAMES

    # --- 3. 滾動特徵 (Recent Form) ---
    logging.debug("計算滾動特徵...")
    # Define the mapping from standardized rolling feature names to original columns
    rolling_mapping = {
        'GoalsScored_home': 'FTHG', 'GoalsConceded_home': 'FTAG',
        'ShotsFor_home': 'HS', 'ShotsAgainst_home': 'AS',
        'ShotsOnTargetFor_home': 'HST', 'ShotsOnTargetAgainst_home': 'AST',
        'CornersFor_home': 'HC', 'CornersAgainst_home': 'AC',
        'FoulsCommited_home': 'HF', 'FoulsSuffered_home': 'AF',
        'YellowsFor_home': 'HY', 'YellowsAgainst_home': 'AY',
        'RedsFor_home': 'HR', 'RedsAgainst_home': 'AR',
        'HTGoalsScored_home': 'HTHG', 'HTGoalsConceded_home': 'HTAG', # Added Half Time Goals

        'GoalsScored_away': 'FTAG', 'GoalsConceded_away': 'FTHG',
        'ShotsFor_away': 'AS', 'ShotsAgainst_away': 'HS',
        'ShotsOnTargetFor_away': 'AST', 'ShotsOnTargetAgainst_away': 'HST',
        'CornersFor_away': 'AC', 'CornersAgainst_away': 'HC',
        'FoulsCommited_away': 'AF', 'FoulsSuffered_away': 'HF',
        'YellowsFor_away': 'AY', 'YellowsAgainst_away': 'HY',
        'RedsFor_away': 'AR', 'RedsAgainst_away': 'HR',
        'HTGoalsScored_away': 'HTAG', 'HTGoalsConceded_away': 'HTHG' # Added Half Time Goals
    }

    for feature_base_key, original_col in rolling_mapping.items():
         is_home_perspective = '_home' in feature_base_key
         hist_df_to_use = home_hist_recent if is_home_perspective else away_hist_recent
         rolling_col_name = f"Avg_{feature_base_key}_Rolling{config.ROLLING_WINDOW_SIZE}"
         rolling_value = np.nan

         if original_col in hist_df_to_use.columns:
             mean_val = hist_df_to_use[original_col].mean()
             rolling_value = mean_val if pd.notna(mean_val) else np.nan

         # Fill NaN rolling stats (optional: use long-term or global)
         if pd.isna(rolling_value):
             if config.FILL_ROLLING_STATS_WITH_LONG_TERM:
                 # Construct the corresponding long-term stat name
                 team_prefix = "Home" if is_home_perspective else "Away"
                 # Need to map original_col back to a potential long-term calculated name
                 # Example: original_col 'FTAG' for away -> 'Away_Avg_FTAG_Long'
                 # Example: original_col 'FTHG' for away -> 'Away_Avg_FTHG_Conceded_Long'
                 long_term_col_suffix = '_Long'
                 if not is_home_perspective: # Away perspective adjustments
                      if original_col == 'FTHG': long_term_col_suffix = '_Conceded_Long'
                      # Add other away concession mappings if needed (e.g., HST -> ShotsOnTargetAgainst)
                 elif is_home_perspective: # Home perspective adjustments
                      if original_col == 'FTAG': long_term_col_suffix = '_Conceded_Long'
                      # Add other home concession mappings

                 long_term_col_name = f"{team_prefix}_Avg_{original_col}{long_term_col_suffix}"

                 lt_val = calculated_values.get(long_term_col_name) # Check if long-term already calculated
                 if pd.notna(lt_val):
                     rolling_value = lt_val
                     #logging.debug(f"填充 {rolling_col_name} with long term ({long_term_col_name}: {lt_val:.2f}).")
                 elif config.FILL_STATS_WITH_GLOBAL_MEAN:
                     rolling_value = global_medians.get(original_col, 0) # Use global median as fallback
                     #logging.debug(f"填充 {rolling_col_name} with global median/0 ({original_col}: {rolling_value:.2f}).")
             elif config.FILL_STATS_WITH_GLOBAL_MEAN:
                 rolling_value = global_medians.get(original_col, 0) # Use global median if long-term fill disabled
                 #logging.debug(f"填充 {rolling_col_name} with global median/0 ({original_col}: {rolling_value:.2f}).")

         calculated_values[rolling_col_name] = rolling_value


    # --- 4. H2H 特徵 ---
    logging.debug("計算 H2H 特徵...")
    # Initialize H2H features with defaults from config or LEAGUE_MEAN_STATS
    h2h_avg_fthg = config.H2H_FILL_AVG_GOALS_H
    h2h_avg_ftag = config.H2H_FILL_AVG_GOALS_A
    h2h_avg_hthg = config.LEAGUE_MEAN_STATS.get('HTHG', 0)
    h2h_avg_htag = config.LEAGUE_MEAN_STATS.get('HTAG', 0)
    h2h_score_mode_encoded = config.score_mode_map.get(config.H2H_FILL_MODE, 0) # Use default mode
    h2h_freq_11 = config.H2H_FILL_FREQ
    h2h_freq_10 = config.H2H_FILL_FREQ
    h2h_freq_00 = config.H2H_FILL_FREQ
    h2h_freq_high_score = config.H2H_FILL_FREQ
    h2h_home_avg_fthg = config.H2H_FILL_AVG_GOALS_H # Avg FTHG when home_team was Home in H2H
    h2h_away_avg_ftag = config.H2H_FILL_AVG_GOALS_A # Avg FTAG when away_team was Away in H2H
    h2h_home_draw_ratio = config.H2H_FILL_DRAW_RATIO # Draw ratio when home_team was Home in H2H

    if num_h2h_games >= config.H2H_MIN_GAMES_FOR_STATS:
        required_h2h_cols = ['FTHG', 'FTAG', 'HTHG', 'HTAG', 'FTR', 'HomeTeam', 'AwayTeam']
        if all(c in h2h_hist.columns for c in required_h2h_cols):
            # Calculate H2H averages considering perspective
            ht_goals_h2h = pd.concat([
                h2h_hist.loc[h2h_hist['HomeTeam'] == home_team, 'FTHG'],
                h2h_hist.loc[h2h_hist['AwayTeam'] == home_team, 'FTAG']
            ])
            at_goals_h2h = pd.concat([
                h2h_hist.loc[h2h_hist['HomeTeam'] == away_team, 'FTHG'],
                h2h_hist.loc[h2h_hist['AwayTeam'] == away_team, 'FTAG']
            ])
            ht_hthg_h2h = pd.concat([ # Home team's HT goals scored in H2H
                 h2h_hist.loc[h2h_hist['HomeTeam'] == home_team, 'HTHG'],
                 h2h_hist.loc[h2h_hist['AwayTeam'] == home_team, 'HTAG']
            ])
            at_htag_h2h = pd.concat([ # Away team's HT goals scored in H2H
                 h2h_hist.loc[h2h_hist['HomeTeam'] == away_team, 'HTHG'],
                 h2h_hist.loc[h2h_hist['AwayTeam'] == away_team, 'HTAG']
            ])

            avg_hg = ht_goals_h2h.mean(); h2h_avg_fthg = avg_hg if pd.notna(avg_hg) else h2h_avg_fthg
            avg_ag = at_goals_h2h.mean(); h2h_avg_ftag = avg_ag if pd.notna(avg_ag) else h2h_avg_ftag
            avg_hthg = ht_hthg_h2h.mean(); h2h_avg_hthg = avg_hthg if pd.notna(avg_hthg) else h2h_avg_hthg
            avg_htag = at_htag_h2h.mean(); h2h_avg_htag = avg_htag if pd.notna(avg_htag) else h2h_avg_htag

            # Score Mode and Frequencies
            h2h_hist.loc[:, 'ScoreStr'] = h2h_hist['FTHG'].astype(int).astype(str) + '-' + h2h_hist['FTAG'].astype(int).astype(str)
            h2h_hist['TotalGoals'] = h2h_hist['FTHG'] + h2h_hist['FTAG']
            score_counts = Counter(h2h_hist['ScoreStr'])
            if score_counts:
                 mode_score = score_counts.most_common(1)[0][0]
                 h2h_score_mode_encoded = config.score_mode_map.get(mode_score, 0) # Map mode to code
                 total_games = len(h2h_hist)
                 h2h_freq_11 = score_counts.get('1-1', 0) / total_games
                 h2h_freq_10 = score_counts.get('1-0', 0) / total_games
                 h2h_freq_00 = score_counts.get('0-0', 0) / total_games
                 h2h_freq_high_score = (h2h_hist['TotalGoals'] >= 4).mean()

            # Home/Away specific H2H stats
            ht_home_past = h2h_hist[h2h_hist['HomeTeam'] == home_team]
            if not ht_home_past.empty:
                avg_hthg_home = ht_home_past['FTHG'].mean()
                h2h_home_avg_fthg = avg_hthg_home if pd.notna(avg_hthg_home) else h2h_home_avg_fthg
                home_draws = (ht_home_past['FTR'] == 'D').sum()
                h2h_home_draw_ratio = home_draws / len(ht_home_past)

            at_away_past = h2h_hist[h2h_hist['AwayTeam'] == away_team]
            if not at_away_past.empty:
                 avg_atag_away = at_away_past['FTAG'].mean()
                 h2h_away_avg_ftag = avg_atag_away if pd.notna(avg_atag_away) else h2h_away_avg_ftag

        else:
            logging.warning(f"H2H calculation for {home_team} vs {away_team} skipped due to missing required columns in H2H history.")
    else:
        logging.warning(f"H2H games ({num_h2h_games}) < threshold ({config.H2H_MIN_GAMES_FOR_STATS}). Using defaults for H2H features.")

    # Store H2H values
    calculated_values['H2H_Avg_FTHG'] = h2h_avg_fthg
    calculated_values['H2H_Avg_FTAG'] = h2h_avg_ftag
    calculated_values['H2H_Avg_HTHG'] = h2h_avg_hthg
    calculated_values['H2H_Avg_HTAG'] = h2h_avg_htag
    calculated_values['H2H_Score_Mode_Encoded'] = h2h_score_mode_encoded
    calculated_values['H2H_Score_Freq_1_1'] = h2h_freq_11
    calculated_values['H2H_Score_Freq_1_0'] = h2h_freq_10
    calculated_values['H2H_Score_Freq_0_0'] = h2h_freq_00
    calculated_values['H2H_High_Score_Freq'] = h2h_freq_high_score
    calculated_values['H2H_Home_Avg_FTHG'] = h2h_home_avg_fthg
    calculated_values['H2H_Away_Avg_FTAG'] = h2h_away_avg_ftag
    calculated_values['H2H_Home_DrawRatio'] = h2h_home_draw_ratio


    # --- 5. 長期主客場特徵 ---
    logging.debug("計算長期特徵...")
    lt_home_stats = {}; lt_away_stats = {}
    # Define columns for which to calculate long-term stats
    home_lt_cols = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR', 'HTHG', 'HTAG']
    away_lt_cols = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR', 'HTHG', 'HTAG']

    if len(home_hist_long) >= min_games_long:
        for col in home_lt_cols:
            if col in home_hist_long.columns:
                 mean_val = home_hist_long[col].mean()
                 if pd.notna(mean_val): lt_home_stats[f'Home_Avg_{col}_Long'] = mean_val

    if len(away_hist_long) >= min_games_long:
         for col in away_lt_cols:
             if col in away_hist_long.columns:
                 mean_val = away_hist_long[col].mean()
                 if pd.notna(mean_val): lt_away_stats[f'Away_Avg_{col}_Long'] = mean_val

    # Store long-term stats, using fallbacks (rolling -> global median -> 0) if LT stat unavailable
    # Home Team Long-Term Stats
    calculated_values['Home_Avg_FTHG_Long'] = lt_home_stats.get('Home_Avg_FTHG_Long', calculated_values.get(f'Avg_GoalsScored_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('FTHG', 0)))
    calculated_values['Home_Avg_FTAG_Conceded_Long'] = lt_home_stats.get('Home_Avg_FTAG_Long', calculated_values.get(f'Avg_GoalsConceded_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('FTAG', 0)))
    calculated_values['Home_Avg_HS_Long'] = lt_home_stats.get('Home_Avg_HS_Long', calculated_values.get(f'Avg_ShotsFor_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HS', 0)))
    calculated_values['Home_Avg_AS_Long'] = lt_home_stats.get('Home_Avg_AS_Long', calculated_values.get(f'Avg_ShotsAgainst_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AS', 0)))
    calculated_values['Home_Avg_HST_Long'] = lt_home_stats.get('Home_Avg_HST_Long', calculated_values.get(f'Avg_ShotsOnTargetFor_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HST', 0)))
    calculated_values['Home_Avg_AST_Long'] = lt_home_stats.get('Home_Avg_AST_Long', calculated_values.get(f'Avg_ShotsOnTargetAgainst_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AST', 0)))
    calculated_values['Home_Avg_HC_Long'] = lt_home_stats.get('Home_Avg_HC_Long', calculated_values.get(f'Avg_CornersFor_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HC', 0)))
    calculated_values['Home_Avg_AC_Long'] = lt_home_stats.get('Home_Avg_AC_Long', calculated_values.get(f'Avg_CornersAgainst_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AC', 0)))
    calculated_values['Home_Avg_HF_Long'] = lt_home_stats.get('Home_Avg_HF_Long', calculated_values.get(f'Avg_FoulsCommited_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HF', 0)))
    calculated_values['Home_Avg_AF_Long'] = lt_home_stats.get('Home_Avg_AF_Long', calculated_values.get(f'Avg_FoulsSuffered_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AF', 0)))
    calculated_values['Home_Avg_HY_Long'] = lt_home_stats.get('Home_Avg_HY_Long', calculated_values.get(f'Avg_YellowsFor_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HY', 0)))
    calculated_values['Home_Avg_AY_Long'] = lt_home_stats.get('Home_Avg_AY_Long', calculated_values.get(f'Avg_YellowsAgainst_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AY', 0)))
    calculated_values['Home_Avg_HR_Long'] = lt_home_stats.get('Home_Avg_HR_Long', calculated_values.get(f'Avg_RedsFor_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HR', 0)))
    calculated_values['Home_Avg_AR_Long'] = lt_home_stats.get('Home_Avg_AR_Long', calculated_values.get(f'Avg_RedsAgainst_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AR', 0)))
    calculated_values['Home_Avg_HTHG_Long'] = lt_home_stats.get('Home_Avg_HTHG_Long', calculated_values.get(f'Avg_HTGoalsScored_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HTHG', 0)))
    calculated_values['Home_Avg_HTAG_Long'] = lt_home_stats.get('Home_Avg_HTAG_Long', calculated_values.get(f'Avg_HTGoalsConceded_home_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HTAG', 0)))

    # Away Team Long-Term Stats (Perspective Shift for Conceded/Against)
    calculated_values['Away_Avg_FTAG_Long'] = lt_away_stats.get('Away_Avg_FTAG_Long', calculated_values.get(f'Avg_GoalsScored_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('FTAG', 0)))
    calculated_values['Away_Avg_FTHG_Conceded_Long'] = lt_away_stats.get('Away_Avg_FTHG_Long', calculated_values.get(f'Avg_GoalsConceded_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('FTHG', 0)))
    calculated_values['Away_Avg_AS_Long'] = lt_away_stats.get('Away_Avg_AS_Long', calculated_values.get(f'Avg_ShotsFor_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AS', 0))) # Away Shots For -> AS
    calculated_values['Away_Avg_HS_Long'] = lt_away_stats.get('Away_Avg_HS_Long', calculated_values.get(f'Avg_ShotsAgainst_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HS', 0))) # Away Shots Against -> HS
    calculated_values['Away_Avg_AST_Long'] = lt_away_stats.get('Away_Avg_AST_Long', calculated_values.get(f'Avg_ShotsOnTargetFor_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AST', 0))) # Away ST For -> AST
    calculated_values['Away_Avg_HST_Long'] = lt_away_stats.get('Away_Avg_HST_Long', calculated_values.get(f'Avg_ShotsOnTargetAgainst_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HST', 0))) # Away ST Against -> HST
    calculated_values['Away_Avg_AC_Long'] = lt_away_stats.get('Away_Avg_AC_Long', calculated_values.get(f'Avg_CornersFor_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AC', 0))) # Away Corners For -> AC
    calculated_values['Away_Avg_HC_Long'] = lt_away_stats.get('Away_Avg_HC_Long', calculated_values.get(f'Avg_CornersAgainst_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HC', 0))) # Away Corners Against -> HC
    calculated_values['Away_Avg_AF_Long'] = lt_away_stats.get('Away_Avg_AF_Long', calculated_values.get(f'Avg_FoulsCommited_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AF', 0))) # Away Fouls Committed -> AF
    calculated_values['Away_Avg_HF_Long'] = lt_away_stats.get('Away_Avg_HF_Long', calculated_values.get(f'Avg_FoulsSuffered_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HF', 0))) # Away Fouls Suffered -> HF
    calculated_values['Away_Avg_AY_Long'] = lt_away_stats.get('Away_Avg_AY_Long', calculated_values.get(f'Avg_YellowsFor_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AY', 0))) # Away Yellows For -> AY
    calculated_values['Away_Avg_HY_Long'] = lt_away_stats.get('Away_Avg_HY_Long', calculated_values.get(f'Avg_YellowsAgainst_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HY', 0))) # Away Yellows Against -> HY
    calculated_values['Away_Avg_AR_Long'] = lt_away_stats.get('Away_Avg_AR_Long', calculated_values.get(f'Avg_RedsFor_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('AR', 0))) # Away Reds For -> AR
    calculated_values['Away_Avg_HR_Long'] = lt_away_stats.get('Away_Avg_HR_Long', calculated_values.get(f'Avg_RedsAgainst_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HR', 0))) # Away Reds Against -> HR
    calculated_values['Away_Avg_HTAG_Long'] = lt_away_stats.get('Away_Avg_HTAG_Long', calculated_values.get(f'Avg_HTGoalsScored_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HTAG', 0))) # Away HT Scored -> HTAG
    calculated_values['Away_Avg_HTHG_Long'] = lt_away_stats.get('Away_Avg_HTHG_Long', calculated_values.get(f'Avg_HTGoalsConceded_away_Rolling{config.ROLLING_WINDOW_SIZE}', global_medians.get('HTHG', 0))) # Away HT Conceded -> HTHG

    # Derived Long-Term Stats (handle potential NaNs)
    home_avg_hc_long = calculated_values.get('Home_Avg_HC_Long')
    home_avg_ac_long = calculated_values.get('Home_Avg_AC_Long')
    home_avg_hst_long = calculated_values.get('Home_Avg_HST_Long')
    home_avg_ast_long = calculated_values.get('Home_Avg_AST_Long')

    calculated_values['Home_Avg_HC_minus_AC_Long'] = home_avg_hc_long - home_avg_ac_long if pd.notna(home_avg_hc_long) and pd.notna(home_avg_ac_long) else np.nan
    calculated_values['Home_Avg_HST_minus_AST_Long'] = home_avg_hst_long - home_avg_ast_long if pd.notna(home_avg_hst_long) and pd.notna(home_avg_ast_long) else np.nan

    # --- 6. 模擬比賽統計特徵 (Simulated Match Stats) ---
    # These are placeholders for actual match stats if predicting a *past* game where stats are known.
    # For *future* games, we must estimate them based on historical averages, adjusted by context.
    logging.debug("模擬比賽統計特徵...")

    # Use long-term averages as the base for simulation
    hst_base = calculated_values.get('Home_Avg_HST_Long', global_medians.get('HST', 0))
    ast_base = calculated_values.get('Away_Avg_AST_Long', global_medians.get('AST', 0)) # Away team's avg AST when away
    hy_base = calculated_values.get('Home_Avg_HY_Long', global_medians.get('HY', 0))
    ay_base = calculated_values.get('Away_Avg_AY_Long', global_medians.get('AY', 0)) # Away team's avg AY when away
    hs_base = calculated_values.get('Home_Avg_HS_Long', global_medians.get('HS', 0))
    as_base = calculated_values.get('Away_Avg_AS_Long', global_medians.get('AS', 0)) # Away team's avg AS when away
    hc_base = calculated_values.get('Home_Avg_HC_Long', global_medians.get('HC', 0))
    ac_base = calculated_values.get('Away_Avg_AC_Long', global_medians.get('AC', 0)) # Away team's avg AC when away
    hf_base = calculated_values.get('Home_Avg_HF_Long', global_medians.get('HF', 0))
    af_base = calculated_values.get('Away_Avg_AF_Long', global_medians.get('AF', 0)) # Away team's avg AF when away
    hr_base = calculated_values.get('Home_Avg_HR_Long', global_medians.get('HR', 0))
    ar_base = calculated_values.get('Away_Avg_AR_Long', global_medians.get('AR', 0)) # Away team's avg AR when away

    # Simple adjustment based on opponent strength (using B365A odds)
    opponent_strength_factor = 1.0
    away_odds = calculated_values.get('B365A')
    if pd.notna(away_odds):
        if away_odds < config.SIMILAR_TEAM_ODDS_THRESHOLD_STRONG: # Strong opponent
            opponent_strength_factor = config.OPPONENT_STRENGTH_ADJUST_FACTOR_STRONG # e.g., 0.9
        elif away_odds > config.SIMILAR_TEAM_ODDS_THRESHOLD_WEAK: # Weak opponent
            opponent_strength_factor = config.OPPONENT_STRENGTH_ADJUST_FACTOR_WEAK # e.g., 1.1

    # Simulate match stats - apply adjustments carefully
    # Home team's attacking stats might decrease against strong opp. (factor < 1)
    # Home team's defensive stats (conceded) might increase against strong opp.
    calculated_values['HST'] = hst_base * opponent_strength_factor if pd.notna(hst_base) else global_medians.get('HST', 0)
    calculated_values['HS'] = hs_base * opponent_strength_factor if pd.notna(hs_base) else global_medians.get('HS', 0)
    calculated_values['HC'] = hc_base * opponent_strength_factor if pd.notna(hc_base) else global_medians.get('HC', 0)
    # Away team's attacking stats (from home perspective: AST, AS, AC) might increase if opponent is weak (factor > 1)
    # Use the inverse factor for opponent's stats from home perspective
    opponent_strength_factor_inv = 1.0 / opponent_strength_factor if opponent_strength_factor != 0 else 1.0
    calculated_values['AST'] = ast_base * opponent_strength_factor_inv if pd.notna(ast_base) else global_medians.get('AST', 0)
    calculated_values['AS'] = as_base * opponent_strength_factor_inv if pd.notna(as_base) else global_medians.get('AS', 0)
    calculated_values['AC'] = ac_base * opponent_strength_factor_inv if pd.notna(ac_base) else global_medians.get('AC', 0)

    # Fouls, Cards - maybe less directly affected by simple odds strength, use base or global
    calculated_values['HF'] = hf_base if pd.notna(hf_base) else global_medians.get('HF', 0)
    calculated_values['AF'] = af_base if pd.notna(af_base) else global_medians.get('AF', 0)
    calculated_values['HY'] = hy_base if pd.notna(hy_base) else global_medians.get('HY', 0)
    calculated_values['AY'] = ay_base if pd.notna(ay_base) else global_medians.get('AY', 0)
    calculated_values['HR'] = hr_base if pd.notna(hr_base) else global_medians.get('HR', 0)
    calculated_values['AR'] = ar_base if pd.notna(ar_base) else global_medians.get('AR', 0)

    # --- 7. 半場特徵 (Simulated HT Stats) ---
    # Use H2H averages first, then long-term, then global as fallbacks
    calculated_values['HTHG'] = calculated_values.get('H2H_Avg_HTHG', calculated_values.get('Home_Avg_HTHG_Long', global_medians.get('HTHG', 0)))
    calculated_values['HTAG'] = calculated_values.get('H2H_Avg_HTAG', calculated_values.get('Away_Avg_HTAG_Long', global_medians.get('HTAG', 0))) # Away perspective long term HT goals scored

    # --- 8. 計算最終依賴的衍生特徵 ---
    logging.debug("計算最終衍生特徵...")
    # Use the *simulated* match stats calculated in step 6 & 7 where available
    hst_sim = calculated_values.get('HST')
    ast_sim = calculated_values.get('AST')
    hs_sim = calculated_values.get('HS')
    as_sim = calculated_values.get('AS')
    hy_sim = calculated_values.get('HY')
    ay_sim = calculated_values.get('AY')
    hr_sim = calculated_values.get('HR')
    ar_sim = calculated_values.get('AR')
    hthg_sim = calculated_values.get('HTHG')
    htag_sim = calculated_values.get('HTAG')
    h2h_draw_ratio_sim = calculated_values.get('H2H_Home_DrawRatio') # Already calculated

    # Shot Efficiency
    calculated_values['HomeShotEff'] = hst_sim / hs_sim if pd.notna(hst_sim) and pd.notna(hs_sim) and hs_sim > 0 else 0
    calculated_values['AwayShotEff'] = ast_sim / as_sim if pd.notna(ast_sim) and pd.notna(as_sim) and as_sim > 0 else 0
    calculated_values['ShotEffDiff'] = calculated_values.get('HomeShotEff', 0) - calculated_values.get('AwayShotEff', 0)

    # Cards and Intensity
    hy_plus_ay_sim = hy_sim + ay_sim if pd.notna(hy_sim) and pd.notna(ay_sim) else np.nan
    calculated_values['HY_plus_AY'] = hy_plus_ay_sim
    total_reds_sim = hr_sim + ar_sim if pd.notna(hr_sim) and pd.notna(ar_sim) else np.nan
    calculated_values['TotalReds'] = total_reds_sim # Potentially used as a feature itself
    if pd.notna(hy_plus_ay_sim) and pd.notna(hs_sim) and pd.notna(as_sim):
        denom = hs_sim + as_sim + 1
        calculated_values['Intensity_YelPerShot'] = hy_plus_ay_sim / denom if denom > 1 else 0
    else:
        calculated_values['Intensity_YelPerShot'] = np.nan

    # Defensive Pressure / Effectiveness (Example - needs refinement)
    # Lower score might mean better defensive pressure relative to shots conceded
    if pd.notna(hst_sim) and pd.notna(hy_plus_ay_sim) and pd.notna(total_reds_sim):
        denom = hy_plus_ay_sim + total_reds_sim * 3 + 1 # Weight reds more
        calculated_values['Home_DefPress_Eff'] = hst_sim / denom if denom > 0 else 0 # HST allowed per card intensity
    else:
        calculated_values['Home_DefPress_Eff'] = np.nan
    if pd.notna(ast_sim) and pd.notna(hy_plus_ay_sim) and pd.notna(total_reds_sim):
        denom = hy_plus_ay_sim + total_reds_sim * 3 + 1
        calculated_values['Away_DefPress_Eff'] = ast_sim / denom if denom > 0 else 0 # AST allowed per card intensity
    else:
        calculated_values['Away_DefPress_Eff'] = np.nan

    # Half-Time Derived Stats
    if pd.notna(hthg_sim) and pd.notna(htag_sim):
        calculated_values['HT_TotalGoals'] = hthg_sim + htag_sim
        calculated_values['HT_GoalDiff'] = hthg_sim - htag_sim
    else:
        calculated_values['HT_TotalGoals'] = np.nan
        calculated_values['HT_GoalDiff'] = np.nan

    # Draw Tendency (Example combining H2H draw ratio and simulated intensity)
    if pd.notna(h2h_draw_ratio_sim) and pd.notna(hy_plus_ay_sim):
        calculated_values['DrawTendency'] = h2h_draw_ratio_sim * (hy_plus_ay_sim + 1) # Higher intensity might correlate less with draws? Needs testing.
    else:
        calculated_values['DrawTendency'] = np.nan

    # Inverse Attack Potential (Example - lower value means higher combined shot target threat)
    if pd.notna(hst_sim) and pd.notna(ast_sim):
        denom = hst_sim + ast_sim + 0.1 # Add small constant to avoid zero division
        calculated_values['InvAttackPot'] = 1.0 / denom if denom > 0.1 else 10.0 # Cap inverse
    else:
        calculated_values['InvAttackPot'] = np.nan

    # Team Strength (Relative to League Average)
    league_avg_fthg = config.LEAGUE_MEAN_STATS.get('FTHG', 1.4)
    league_avg_ftag = config.LEAGUE_MEAN_STATS.get('FTAG', 1.2)
    home_strength_stat = calculated_values.get('Home_Avg_FTHG_Long') # Use long-term avg goals scored at home
    away_strength_stat = calculated_values.get('Away_Avg_FTAG_Long') # Use long-term avg goals scored away
    calculated_values['Team_Strength_Home'] = home_strength_stat / league_avg_fthg if pd.notna(home_strength_stat) and league_avg_fthg > 0 else 1.0
    calculated_values['Team_Strength_Away'] = away_strength_stat / league_avg_ftag if pd.notna(away_strength_stat) and league_avg_ftag > 0 else 1.0


    # --- 9. 將計算值填入最終的 Series ---
    # Iterate through the *required* features_list for the model
    for feature_name in features_list:
        if feature_name in calculated_values and pd.notna(calculated_values[feature_name]):
            simulated_features[feature_name] = calculated_values[feature_name]
        else:
            # If a required feature wasn't calculated, try to fill it
            # Priority: Global Median -> 0
            fill_val = global_medians.get(feature_name) # Try global median first
            if pd.isna(fill_val): # If global median is also NaN or feature not in median dict
                fill_val = 0 # Final fallback
                logging.debug(f"最終填充 '{feature_name}' with 0 (not found in calculated or medians).")
            else:
                logging.debug(f"最終填充 '{feature_name}' with global median {fill_val:.2f}.")
            simulated_features[feature_name] = fill_val

    # --- 10. 最終檢查和返回 ---
    # Ensure the returned Series has the exact index expected by the model
    simulated_features = simulated_features.reindex(features_list)
    if simulated_features.isnull().any():
        missing_final = simulated_features[simulated_features.isna()].index.tolist()
        logging.error(f"!!! 模擬特徵最終仍含 NaN for required features: {missing_final} !!!")
        # Attempt final fill with 0 for safety, though this indicates a potential issue above
        simulated_features = simulated_features.fillna(0)
        # return None # Or return the filled series with a warning
    else:
        logging.info("特徵模擬/填充完成。")

    return simulated_features

# --- predict_proba_and_top_n (保持不變) ---
def predict_proba_and_top_n(model_pkg, features_simulated):
    model_fthg = model_pkg.get('FTHG_model'); model_ftag = model_pkg.get('FTAG_model')
    if not model_fthg or not model_ftag: logging.error("模型包不完整"); return None, None
    try:
        # Ensure features_simulated is in the correct format (DataFrame)
        if isinstance(features_simulated, pd.Series):
            X_pred = pd.DataFrame([features_simulated])
        elif isinstance(features_simulated, pd.DataFrame):
             X_pred = features_simulated # Assume already correct
        else:
             logging.error(f"Unexpected type for features_simulated: {type(features_simulated)}")
             return None, None

        # Ensure columns match the order expected by the model
        # (Joblib usually handles this, but good practice to be aware)
        # if hasattr(model_fthg, 'feature_names_in_'):
        #     X_pred = X_pred[model_fthg.feature_names_in_]
        # elif hasattr(model_fthg, 'get_booster') and hasattr(model_fthg.get_booster(), 'feature_names'): # XGBoost
        #      X_pred = X_pred[model_fthg.get_booster().feature_names]

        pred_probs_fthg = model_fthg.predict_proba(X_pred)[0]; pred_probs_ftag = model_ftag.predict_proba(X_pred)[0]
        max_goals = config.CLASSIFICATION_MAX_GOALS; num_classes = max_goals + 1; possible_scores=list(product(range(num_classes),range(num_classes))); score_labels=[f"{i}-{j}" for i,j in possible_scores]; score_probs={}

        # Calculate combined probability for each exact score
        for score_idx, (i, j) in enumerate(possible_scores):
            # Ensure indices i and j are within the bounds of the predicted probabilities array
            if i < len(pred_probs_fthg) and j < len(pred_probs_ftag):
                 p_hg = pred_probs_fthg[i]
                 p_ag = pred_probs_ftag[j]
                 score_probs[score_labels[score_idx]] = p_hg * p_ag
            else:
                 # This case should ideally not happen if num_classes matches model output
                 logging.warning(f"Index out of bounds ({i}, {j}) for prob arrays len ({len(pred_probs_fthg)}, {len(pred_probs_ftag)}). Score {score_labels[score_idx]} skipped.")
                 score_probs[score_labels[score_idx]] = 0 # Assign 0 probability

        probs_series = pd.Series(score_probs, dtype=np.float64)

        # Normalize probabilities to sum to 1 (important after multiplication)
        total_prob_before_norm = probs_series.sum()
        if total_prob_before_norm > 1e-9:
             probs_series = probs_series / total_prob_before_norm
        else:
             # Handle case where all probabilities are zero (should be rare)
             logging.warning("Total score probability is near zero before normalization. Assigning uniform probability.")
             probs_series = pd.Series(1.0 / len(score_labels), index=score_labels)


        # Optional: Apply 1-1 correction factor
        if '1-1' in probs_series.index and config.CORRECT_1_1_PROB_FACTOR < 1.0:
            probs_series['1-1'] = probs_series['1-1'] * config.CORRECT_1_1_PROB_FACTOR
            # Re-normalize after correction
            total_prob_after_corr = probs_series.sum()
            if total_prob_after_corr > 1e-9:
                probs_series = probs_series / total_prob_after_corr
            else:
                 logging.warning("Total score probability is near zero after 1-1 correction. Assigning uniform probability.")
                 probs_series = pd.Series(1.0 / len(score_labels), index=score_labels)


        # Get Top N scores
        top_n = config.TOP_N_SCORES; top_n_scores = probs_series.sort_values(ascending=False).head(top_n)
        return probs_series, top_n_scores

    except AttributeError as ae:
        logging.error(f"Model might not be fitted or is wrong type (AttributeError): {ae}")
        import traceback; traceback.print_exc();
        return None, None
    except ValueError as ve:
         logging.error(f"Prediction input shape or value error: {ve}")
         import traceback; traceback.print_exc();
         return None, None
    except Exception as e:
        logging.error(f"預測概率時出錯: {e}");
        import traceback; traceback.print_exc();
        return None, None


# --- 主程序入口 (__main__) ---
if __name__ == "__main__":
    logging.info("--- 啟動未來比賽預測腳本 ---")
    # 加載資產
    model_name_base = config.MODEL_TO_OPTIMIZE.replace('_classifier',''); is_optimized = True
    model_package, features_trained, _ = load_prediction_assets(model_name_base, config.OUTPUT_FOLDER, optimized=is_optimized)
    historical_data = load_historical_data(config.DATA_WITH_FEATURES_PATH)
    if not model_package or not features_trained or historical_data is None: logging.error("加載資產失敗，終止。"); exit()

    # 獲取用戶輸入
    print("\n--- 請輸入比賽信息 ---"); home_team_input = input("主隊名稱: ").strip(); away_team_input = input("客隊名稱: ").strip(); date_input = input("比賽日期 (DD/MM/YYYY 或 DD/MM/YY): ").strip()
    print("--- 請輸入關鍵賠率 (若無請 Enter) ---")
    try: b365h = float(input("B365H: ") or 0);
    except ValueError: b365h = 0
    try: b365d = float(input("B365D: ") or 0);
    except ValueError: b365d = 0
    try: b365a = float(input("B365A: ") or 0);
    except ValueError: b365a = 0
    input_odds = {'B365H': b365h if b365h > 0 else np.nan, 'B365D': b365d if b365d > 0 else np.nan, 'B365A': b365a if b365a > 0 else np.nan}

    # 模擬特徵
    simulated_features_series = simulate_features_for_prediction(home_team_input, away_team_input, date_input, input_odds, historical_data, features_trained)

    # 預測
    if simulated_features_series is not None:
        all_probs, top_n = predict_proba_and_top_n(model_package, simulated_features_series)
        if top_n is not None: print("\n--- 預測結果 ---"); print(f"比賽: {home_team_input} vs {away_team_input} ({date_input})"); print(f"預測 Top {config.TOP_N_SCORES} 最可能比分:"); [print(f"  - {score}: {prob:.3f}") for score, prob in top_n.items()]
        else: print("預測失敗。")
    else: print("特徵模擬失敗。")
    logging.info("--- 預測腳本執行完畢 ---")