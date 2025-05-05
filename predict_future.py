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
    """
    Simulates features for a single future match based on historical data,
    ensuring all features in features_list are generated or filled. Includes detailed logging.

    Args:
        home_team (str): Home team name.
        away_team (str): Away team name.
        match_date (str or pd.Timestamp): Match date.
        odds (dict): Dictionary of pre-match odds available (e.g., {'B365H': 2.1, ...}).
        historical_df (pd.DataFrame): DataFrame with historical match data.
                                       MUST have 'global_medians' stored in its attrs.
        features_list (list): List of feature names expected by the model.

    Returns:
        pd.Series or None: A Series with index matching features_list and calculated/filled values,
                           or None if critical error occurs.
    """
    logging.info(f"Simulating features for {home_team} vs {away_team} ({match_date}) - Target Features: {len(features_list)}")

    # --- 0. Initialization and Preparations ---
    # Initialize the final Series with expected index and NaN values
    simulated_features = pd.Series(index=features_list, dtype=float)
    calculated_intermediate = {} # Optional: Store intermediate results

    # *** Date Parsing ***
    try:
        if isinstance(match_date, str):
             match_date_dt = pd.to_datetime(match_date, dayfirst=True)
        elif isinstance(match_date, pd.Timestamp):
             match_date_dt = match_date
        else: raise ValueError(f"Invalid match_date type: {type(match_date)}")
    except Exception as e_date:
        try: match_date_dt = pd.to_datetime(match_date)
        except Exception as e_date2:
            logging.error(f"Cannot parse date '{match_date}': {e_date} / {e_date2}"); return None

    # *** Historical Data Check ***
    if historical_df is None or historical_df.empty:
        logging.error("Historical data is empty."); return None

    # *** CRITICAL CHECK: global_medians ***
    global_medians = historical_df.attrs.get('global_medians', {})
    if not global_medians:
        logging.error("CRITICAL: historical_df.attrs['global_medians'] is EMPTY or not found! Fallback filling will likely fail.")
        # Consider calculating medians here as a last resort if absolutely necessary
        # numeric_cols_hist = historical_df.select_dtypes(include=np.number).columns
        # global_medians = historical_df[numeric_cols_hist].median().fillna(0).to_dict()
        # logging.warning("Attempted to recalculate global_medians.")
        # if not global_medians: return None # Fail if medians are crucial and cannot be obtained
    else:
        logging.info(f"Global medians loaded. Count: {len(global_medians)}")
        # Log some potentially problematic keys from previous errors
        logging.debug(f"Median Check - AY: {global_medians.get('AY', 'MISSING')}, HF: {global_medians.get('HF', 'MISSING')}, BWD: {global_medians.get('BWD', 'MISSING')}, WHD: {global_medians.get('WHD', 'MISSING')}")
        # Check if a complex key exists (it shouldn't)
        complex_key_example = 'Avg_GoalsConceded_away_Rolling5'
        logging.debug(f"Median Check - {complex_key_example}: {global_medians.get(complex_key_example, 'Key Not Expected Here')}")


    # *** Filter historical data ***
    hist_before_match = historical_df[historical_df['Date'] < match_date_dt].copy()
    if hist_before_match.empty:
        logging.warning(f"No historical data found before {match_date_dt}. Calculations will use defaults/medians.")

    # --- 1. Direct Features (Odds, etc.) ---
    logging.debug("Step 1: Processing Direct Features...")
    # B365
    b365h = odds.get('B365H', np.nan); b365d = odds.get('B365D', np.nan); b365a = odds.get('B365A', np.nan)
    prob_h = 1.0 / b365h if pd.notna(b365h) and b365h > 0 else np.nan
    prob_d = 1.0 / b365d if pd.notna(b365d) and b365d > 0 else np.nan
    prob_a = 1.0 / b365a if pd.notna(b365a) and b365a > 0 else np.nan
    if pd.isna(prob_h) and config.FILL_PROB_WITH_DEFAULT: prob_h = config.DEFAULT_PROB_H
    if pd.isna(prob_d) and config.FILL_PROB_WITH_DEFAULT: prob_d = config.DEFAULT_PROB_D
    if pd.isna(prob_a) and config.FILL_PROB_WITH_DEFAULT: prob_a = config.DEFAULT_PROB_A
    calculated_intermediate['B365H_Prob_val'] = prob_h
    calculated_intermediate['B365D_Prob_val'] = prob_d
    calculated_intermediate['B365A_Prob_val'] = prob_a

    direct_features_map = {
        'B365H': b365h if pd.notna(b365h) else (1.0/config.DEFAULT_PROB_H if config.FILL_PROB_WITH_DEFAULT else np.nan),
        'B365D': b365d if pd.notna(b365d) else (1.0/config.DEFAULT_PROB_D if config.FILL_PROB_WITH_DEFAULT else np.nan),
        'B365A': b365a if pd.notna(b365a) else (1.0/config.DEFAULT_PROB_A if config.FILL_PROB_WITH_DEFAULT else np.nan),
        'B365H_Prob': prob_h, 'B365D_Prob': prob_d, 'B365A_Prob': prob_a,
        'Referee_coded': 0
    }
    # Other Raw Odds
    other_odds_cols = ['BWA', 'BWD', 'BWH', 'IWA', 'IWD', 'IWH', 'PSA', 'PSD', 'PSH',
                       'PSCA', 'PSCD', 'PSCH', 'VCA', 'VCD', 'VCH', 'WHA', 'WHD', 'WHH']
    for odd_col in other_odds_cols:
         # Use input 'odds' dict first, then global median, finally NaN
         odd_value = odds.get(odd_col, global_medians.get(odd_col, np.nan))
         direct_features_map[odd_col] = odd_value
         # logging.debug(f"Direct Assign Prep - {odd_col}: {odd_value}") # Verbose

    # Derived odds/prob features
    derived_features_map = {}
    if 'Flat_Draw_Prob' in features_list:
         if pd.notna(prob_d): derived_features_map['Flat_Draw_Prob'] = prob_d
         elif 'IWD' in direct_features_map and pd.notna(direct_features_map['IWD']) and direct_features_map['IWD'] > 0:
              derived_features_map['Flat_Draw_Prob'] = 1.0 / direct_features_map['IWD']
         else: derived_features_map['Flat_Draw_Prob'] = config.DEFAULT_PROB_D
    # Add other derived odds if needed (e.g., B365_HP_minus_DP) and check if in features_list

    # Assign direct and derived odds to the final Series
    for feature_name, value in {**direct_features_map, **derived_features_map}.items():
        if feature_name in features_list:
             # logging.debug(f"Assigning Direct/Odds Feature: {feature_name} = {value}")
             simulated_features[feature_name] = value # Assign (might be NaN)


    # --- 2. Prepare Historical Subsets ---
    logging.debug("Step 2: Preparing historical subsets...")
    window_size = config.ROLLING_WINDOW_SIZE
    home_hist_recent = hist_before_match[hist_before_match['HomeTeam'] == home_team].sort_values('Date', ascending=False).head(window_size)
    away_hist_recent = hist_before_match[hist_before_match['AwayTeam'] == away_team].sort_values('Date', ascending=False).head(window_size)
    home_hist_long = hist_before_match[hist_before_match['HomeTeam'] == home_team]
    away_hist_long = hist_before_match[hist_before_match['AwayTeam'] == away_team]
    h2h_hist_cond = (((hist_before_match['HomeTeam'] == home_team) & (hist_before_match['AwayTeam'] == away_team)) |
                     ((hist_before_match['HomeTeam'] == away_team) & (hist_before_match['AwayTeam'] == home_team)))
    h2h_hist = hist_before_match[h2h_hist_cond].copy().sort_values('Date', ascending=False)
    num_h2h_games = len(h2h_hist)
    min_games_long = config.LONG_TERM_STATS_MIN_GAMES

    # --- 3. Rolling Window Features ---
    logging.debug("Step 3: Calculating Rolling Window Features...")
    rolling_mapping = { # Make sure ALL potential rolling features are mapped
        'GoalsScored_home': 'FTHG', 'GoalsConceded_home': 'FTAG', 'ShotsFor_home': 'HS', 'ShotsAgainst_home': 'AS',
        'ShotsOnTargetFor_home': 'HST', 'ShotsOnTargetAgainst_home': 'AST', 'CornersFor_home': 'HC', 'CornersAgainst_home': 'AC',
        'FoulsCommited_home': 'HF', 'FoulsSuffered_home': 'AF', 'YellowsFor_home': 'HY', 'YellowsAgainst_home': 'AY',
        'RedsFor_home': 'HR', 'RedsAgainst_home': 'AR', 'HTGoalsScored_home': 'HTHG', 'HTGoalsConceded_home': 'HTAG',
        'GoalsScored_away': 'FTAG', 'GoalsConceded_away': 'FTHG', 'ShotsFor_away': 'AS', 'ShotsAgainst_away': 'HS',
        'ShotsOnTargetFor_away': 'AST', 'ShotsOnTargetAgainst_away': 'HST', 'CornersFor_away': 'AC', 'CornersAgainst_away': 'HC',
        'FoulsCommited_away': 'AF', 'FoulsSuffered_away': 'HF', 'YellowsFor_away': 'AY', 'YellowsAgainst_away': 'HY',
        'RedsFor_away': 'AR', 'RedsAgainst_away': 'HR', 'HTGoalsScored_away': 'HTAG', 'HTGoalsConceded_away': 'HTHG'
    }
    for feature_base_key, original_col in rolling_mapping.items():
         rolling_col_name = f"Avg_{feature_base_key}_Rolling{window_size}"
         if rolling_col_name in features_list:
             is_home_perspective = '_home' in feature_base_key
             hist_df_to_use = home_hist_recent if is_home_perspective else away_hist_recent
             rolling_value = np.nan # Start with NaN
             if not hist_df_to_use.empty and original_col in hist_df_to_use.columns:
                 # Ensure the column has numeric data before calculating mean
                 if pd.api.types.is_numeric_dtype(hist_df_to_use[original_col]):
                     mean_val = hist_df_to_use[original_col].mean()
                     if pd.notna(mean_val): rolling_value = mean_val
                 else:
                      logging.warning(f"Rolling feature base column '{original_col}' is not numeric in recent history. Cannot calculate mean.")
             # logging.debug(f"Assigning Rolling Feature: {rolling_col_name} = {rolling_value}")
             simulated_features[rolling_col_name] = rolling_value # Assign (might be NaN)
             calculated_intermediate[rolling_col_name] = rolling_value # Store intermediate

    # --- 4. H2H Features ---
    logging.debug("Step 4: Calculating H2H Features...")
    h2h_results = {} # Store calculated H2H values
    h2h_defaults = { # Define defaults for ALL H2H features expected by the model
        'H2H_Avg_FTHG': config.H2H_FILL_AVG_GOALS_H, 'H2H_Avg_FTAG': config.H2H_FILL_AVG_GOALS_A,
        'H2H_Avg_HTHG': config.LEAGUE_MEAN_STATS.get('HTHG', 0), 'H2H_Avg_HTAG': config.LEAGUE_MEAN_STATS.get('HTAG', 0),
        'H2H_Score_Mode_Encoded': config.score_mode_map.get(config.H2H_FILL_MODE, 0),
        'H2H_Score_Freq_1_1': config.H2H_FILL_FREQ, 'H2H_Score_Freq_1_0': config.H2H_FILL_FREQ, 'H2H_Score_Freq_0_0': config.H2H_FILL_FREQ,
        'H2H_High_Score_Freq': config.H2H_FILL_FREQ, 'H2H_Home_Avg_FTHG': config.H2H_FILL_AVG_GOALS_H,
        'H2H_Away_Avg_FTAG': config.H2H_FILL_AVG_GOALS_A, 'H2H_Home_DrawRatio': config.H2H_FILL_DRAW_RATIO
    }
    # Filter features_list to only those starting with H2H_
    h2h_features_needed = [f for f in features_list if f.startswith('H2H_')]

    if h2h_features_needed: # Only proceed if any H2H features are actually needed
        if num_h2h_games >= config.H2H_MIN_GAMES_FOR_STATS:
            required_h2h_cols = ['FTHG', 'FTAG', 'HTHG', 'HTAG', 'FTR', 'HomeTeam', 'AwayTeam'] # Base requirements
            # Dynamically add more required columns based on needed features
            if 'H2H_High_Score_Freq' in h2h_features_needed and 'TotalGoals' not in h2h_hist.columns:
                 if 'FTHG' in h2h_hist.columns and 'FTAG' in h2h_hist.columns:
                      h2h_hist['TotalGoals'] = h2h_hist['FTHG'] + h2h_hist['FTAG']
                 else: required_h2h_cols.extend(['FTHG', 'FTAG']) # Ensure base goals are checked
            # ... add more dynamic checks if other H2H features require specific columns ...

            if all(c in h2h_hist.columns for c in set(required_h2h_cols)):
                try: # Wrap calculation in try-except
                    ht_goals_h2h = pd.concat([h2h_hist.loc[h2h_hist['HomeTeam'] == home_team, 'FTHG'], h2h_hist.loc[h2h_hist['AwayTeam'] == home_team, 'FTAG']])
                    at_goals_h2h = pd.concat([h2h_hist.loc[h2h_hist['HomeTeam'] == away_team, 'FTHG'], h2h_hist.loc[h2h_hist['AwayTeam'] == away_team, 'FTAG']])
                    ht_hthg_h2h = pd.concat([h2h_hist.loc[h2h_hist['HomeTeam'] == home_team, 'HTHG'], h2h_hist.loc[h2h_hist['AwayTeam'] == home_team, 'HTAG']])
                    at_htag_h2h = pd.concat([h2h_hist.loc[h2h_hist['HomeTeam'] == away_team, 'HTHG'], h2h_hist.loc[h2h_hist['AwayTeam'] == away_team, 'HTAG']])

                    h2h_results['H2H_Avg_FTHG'] = ht_goals_h2h.mean() if not ht_goals_h2h.empty else np.nan
                    h2h_results['H2H_Avg_FTAG'] = at_goals_h2h.mean() if not at_goals_h2h.empty else np.nan
                    h2h_results['H2H_Avg_HTHG'] = ht_hthg_h2h.mean() if not ht_hthg_h2h.empty else np.nan
                    h2h_results['H2H_Avg_HTAG'] = at_htag_h2h.mean() if not at_htag_h2h.empty else np.nan

                    h2h_hist.loc[:, 'ScoreStr'] = h2h_hist['FTHG'].astype(int).astype(str) + '-' + h2h_hist['FTAG'].astype(int).astype(str)
                    if 'TotalGoals' not in h2h_hist.columns: h2h_hist['TotalGoals'] = h2h_hist['FTHG'] + h2h_hist['FTAG']
                    score_counts = Counter(h2h_hist['ScoreStr'])
                    if score_counts:
                         total_games = len(h2h_hist)
                         mode_score = score_counts.most_common(1)[0][0]
                         h2h_results['H2H_Score_Mode_Encoded'] = config.score_mode_map.get(mode_score, 0)
                         h2h_results['H2H_Score_Freq_1_1'] = score_counts.get('1-1', 0) / total_games
                         h2h_results['H2H_Score_Freq_1_0'] = score_counts.get('1-0', 0) / total_games
                         h2h_results['H2H_Score_Freq_0_0'] = score_counts.get('0-0', 0) / total_games
                         h2h_results['H2H_High_Score_Freq'] = (h2h_hist['TotalGoals'] >= 4).mean() if 'TotalGoals' in h2h_hist else np.nan

                    ht_home_past = h2h_hist[h2h_hist['HomeTeam'] == home_team]
                    if not ht_home_past.empty:
                        h2h_results['H2H_Home_Avg_FTHG'] = ht_home_past['FTHG'].mean()
                        h2h_results['H2H_Home_DrawRatio'] = (ht_home_past['FTR'] == 'D').mean()
                    at_away_past = h2h_hist[h2h_hist['AwayTeam'] == away_team]
                    if not at_away_past.empty:
                        h2h_results['H2H_Away_Avg_FTAG'] = at_away_past['FTAG'].mean()

                except Exception as e_h2h_calc:
                    logging.error(f"Error during H2H calculation: {e_h2h_calc}", exc_info=True)
                    # Keep h2h_results empty/partially filled, defaults will be used
            else: logging.warning(f"H2H calculation skipped: missing required columns {set(required_h2h_cols) - set(h2h_hist.columns)}.")
        else: logging.warning(f"H2H games ({num_h2h_games}) < threshold. Using defaults.")

        # Assign H2H values to final Series, using defaults if not calculated
        for feature_name in h2h_features_needed:
            value = h2h_results.get(feature_name, h2h_defaults.get(feature_name, np.nan))
            # logging.debug(f"Assigning H2H Feature: {feature_name} = {value}")
            simulated_features[feature_name] = value # Assign (could be NaN)
            calculated_intermediate[feature_name] = value

    # --- 5. Long-Term Features ---
    logging.debug("Step 5: Calculating Long-Term Features...")
    lt_home_stats = {}; lt_away_stats = {}
    lt_features_needed = [f for f in features_list if '_Long' in f and 'minus' not in f]

    if lt_features_needed:
        home_lt_cols_needed = list(set([c.replace('Home_Avg_', '').replace('_Long', '').replace('_Conceded','') for c in lt_features_needed if c.startswith('Home_Avg_')]))
        away_lt_cols_needed = list(set([c.replace('Away_Avg_', '').replace('_Long', '').replace('_Conceded','') for c in lt_features_needed if c.startswith('Away_Avg_')]))

        # Calculate LT means only for needed base columns present in historical data
        if len(home_hist_long) >= min_games_long:
            for col in home_lt_cols_needed:
                if col in home_hist_long.columns and pd.api.types.is_numeric_dtype(home_hist_long[col]):
                     mean_val = home_hist_long[col].mean()
                     if pd.notna(mean_val): lt_home_stats[f'Home_Avg_{col}_Long'] = mean_val
        if len(away_hist_long) >= min_games_long:
             for col in away_lt_cols_needed:
                 if col in away_hist_long.columns and pd.api.types.is_numeric_dtype(away_hist_long[col]):
                     mean_val = away_hist_long[col].mean()
                     if pd.notna(mean_val): lt_away_stats[f'Away_Avg_{col}_Long'] = mean_val # Store with base key

        # Assign LT values to final Series
        for feature_name in lt_features_needed:
             value = np.nan # Default to NaN
             if feature_name.startswith('Home_Avg_'):
                  value = lt_home_stats.get(feature_name) # Direct lookup
             elif feature_name.startswith('Away_Avg_'):
                   # Map to the key used in lt_away_stats dict
                   original_stat_key = feature_name.replace('Away_Avg_', '').replace('_Long', '').replace('_Conceded','')
                   lt_stat_key_in_dict = f'Away_Avg_{original_stat_key}_Long'
                   value = lt_away_stats.get(lt_stat_key_in_dict)

             # logging.debug(f"Assigning LT Feature: {feature_name} = {value}")
             simulated_features[feature_name] = value # Assign (might be NaN)
             calculated_intermediate[feature_name] = value

        # Calculate derived long-term stats (after base LT stats are potentially assigned)
        if 'Home_Avg_HC_minus_AC_Long' in features_list:
             hc_long = simulated_features.get('Home_Avg_HC_Long') # Use .get() for safety
             ac_long = simulated_features.get('Home_Avg_AC_Long')
             derived_val = hc_long - ac_long if pd.notna(hc_long) and pd.notna(ac_long) else np.nan
             simulated_features['Home_Avg_HC_minus_AC_Long'] = derived_val
             calculated_intermediate['Home_Avg_HC_minus_AC_Long'] = derived_val
        if 'Home_Avg_HST_minus_AST_Long' in features_list:
             hst_long = simulated_features.get('Home_Avg_HST_Long')
             ast_long = simulated_features.get('Home_Avg_AST_Long')
             derived_val = hst_long - ast_long if pd.notna(hst_long) and pd.notna(ast_long) else np.nan
             simulated_features['Home_Avg_HST_minus_AST_Long'] = derived_val
             calculated_intermediate['Home_Avg_HST_minus_AST_Long'] = derived_val


    # --- 6. Simulate Match Stats ---
    logging.debug("Step 6: Simulating Match Stats...")
    sim_stats_needed = ['HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR', 'HTHG', 'HTAG']
    sim_stats_map_to_longterm = { # Map simulated stat to its long-term base value key
        'HS': 'Home_Avg_HS_Long', 'AS': 'Away_Avg_AS_Long', 'HST': 'Home_Avg_HST_Long', 'AST': 'Away_Avg_AST_Long',
        'HC': 'Home_Avg_HC_Long', 'AC': 'Away_Avg_AC_Long', 'HF': 'Home_Avg_HF_Long', 'AF': 'Away_Avg_AF_Long',
        'HY': 'Home_Avg_HY_Long', 'AY': 'Away_Avg_AY_Long', 'HR': 'Home_Avg_HR_Long', 'AR': 'Away_Avg_AR_Long',
        'HTHG': 'Home_Avg_HTHG_Long', 'HTAG': 'Away_Avg_HTAG_Long'
    }
    opponent_strength_factor = 1.0; opponent_strength_factor_inv = 1.0
    b365a_sim = simulated_features.get('B365A') # Use value already assigned or NaN
    if pd.notna(b365a_sim):
        if b365a_sim < config.SIMILAR_TEAM_ODDS_THRESHOLD_STRONG: opponent_strength_factor = config.OPPONENT_STRENGTH_ADJUST_FACTOR_STRONG
        elif b365a_sim > config.SIMILAR_TEAM_ODDS_THRESHOLD_WEAK: opponent_strength_factor = config.OPPONENT_STRENGTH_ADJUST_FACTOR_WEAK
        opponent_strength_factor_inv = 1.0 / opponent_strength_factor if opponent_strength_factor != 0 else 1.0

    for stat in sim_stats_needed:
        if stat in features_list:
            longterm_key = sim_stats_map_to_longterm.get(stat)
            # *** Use .get() on simulated_features as LT value might be NaN ***
            base_value = simulated_features.get(longterm_key)
            if pd.isna(base_value): base_value = global_medians.get(stat, 0)

            sim_value = base_value
            if stat in ['HS', 'HST', 'HC']: sim_value = base_value * opponent_strength_factor
            elif stat in ['AS', 'AST', 'AC']: sim_value = base_value * opponent_strength_factor_inv
            # logging.debug(f"Assigning Simulated Stat: {stat} = {sim_value}")
            simulated_features[stat] = sim_value
            calculated_intermediate[stat] = sim_value


    # --- 7. Half-Time Features (already simulated in step 6 if needed) ---
    # --- 8. Calculate Final Derived Features ---
    logging.debug("Step 8: Calculating Final Derived Features...")
    # Calculate ONLY if the derived feature is in features_list and dependencies are met
    if 'HomeShotEff' in features_list or 'AwayShotEff' in features_list or 'ShotEffDiff' in features_list:
         hst_sim = simulated_features.get('HST'); hs_sim = simulated_features.get('HS')
         ast_sim = simulated_features.get('AST'); as_sim = simulated_features.get('AS')
         if 'HomeShotEff' in features_list:
              val = hst_sim / hs_sim if pd.notna(hs_sim) and hs_sim > 0 and pd.notna(hst_sim) else 0
              simulated_features['HomeShotEff'] = val
              calculated_intermediate['HomeShotEff'] = val # Store for diff
         if 'AwayShotEff' in features_list:
              val = ast_sim / as_sim if pd.notna(as_sim) and as_sim > 0 and pd.notna(ast_sim) else 0
              simulated_features['AwayShotEff'] = val
              calculated_intermediate['AwayShotEff'] = val # Store for diff
         if 'ShotEffDiff' in features_list:
              home_eff = calculated_intermediate.get('HomeShotEff', 0)
              away_eff = calculated_intermediate.get('AwayShotEff', 0)
              simulated_features['ShotEffDiff'] = home_eff - away_eff

    if 'HY_plus_AY' in features_list:
         hy_sim = simulated_features.get('HY'); ay_sim = simulated_features.get('AY')
         val = hy_sim + ay_sim if pd.notna(hy_sim) and pd.notna(ay_sim) else np.nan
         simulated_features['HY_plus_AY'] = val
         calculated_intermediate['HY_plus_AY'] = val

    # Add other derived features using .get() on simulated_features for dependencies
    # Example:
    # if 'Intensity_YelPerShot' in features_list:
    #     yel_sum = simulated_features.get('HY_plus_AY')
    #     hs_sim = simulated_features.get('HS')
    #     as_sim = simulated_features.get('AS')
    #     if pd.notna(yel_sum) and pd.notna(hs_sim) and pd.notna(as_sim):
    #          denom = hs_sim + as_sim + 1
    #          simulated_features['Intensity_YelPerShot'] = yel_sum / denom if denom > 1 else 0
    #     else:
    #          simulated_features['Intensity_YelPerShot'] = np.nan


    # --- 9. Final Fallback Fill for any remaining NaNs ---
    logging.debug("Step 9: Final Fallback Fill...")
    nan_features_before_final_fill = simulated_features[simulated_features.isna()]
    if not nan_features_before_final_fill.empty:
        logging.warning(f"Features still NaN before final fill: {len(nan_features_before_final_fill)} features.")
        logging.debug(f"NaN features list: {nan_features_before_final_fill.index.tolist()}")

        for feature_name in nan_features_before_final_fill.index:
            # *** More robust fallback: Check base stat median if complex name ***
            median_val = global_medians.get(feature_name) # Try direct name first
            if pd.isna(median_val):
                # Try to extract base stat/odd name for complex features
                base_name = None
                parts = feature_name.split('_')
                if '_Rolling' in feature_name and len(parts) > 1: base_name = parts[1]
                elif '_Long' in feature_name and len(parts) > 2 and 'minus' not in feature_name : base_name = parts[2]
                elif feature_name.startswith('H2H_Avg') and len(parts)>2 : base_name=parts[2] # e.g., H2H_Avg_FTHG -> FTHG
                # Add more specific parsing if needed based on your names

                if base_name: median_val = global_medians.get(base_name)
                # logging.debug(f"Fallback for '{feature_name}': Base='{base_name}', Median={median_val}")

            fill_val = median_val if pd.notna(median_val) else 0 # Use median if found, else 0
            # logging.debug(f"Fallback for '{feature_name}': Final fill value = {fill_val}")
            simulated_features[feature_name] = fill_val

            # Final check after fill
            if pd.isna(simulated_features[feature_name]):
                 logging.error(f"!!! CRITICAL: Feature '{feature_name}' is STILL NaN after ALL fallbacks! Setting to 0.")
                 simulated_features[feature_name] = 0
    else:
         logging.debug("No NaNs detected before final return.")

     # --- 10. Final Checks and Return (Forced Reindex and Fill) ---
    logging.debug("Step 10: Final Checks and Forced Reindex/Fill...")

    # *** 強制確保返回的 Series 的 index 與 features_list 完全一致 ***
    # 即使前面的步驟都正確，這一步可以作為最終保險
    try:
        # 使用 features_list 重新索引 simulated_features
        # 這會保留匹配索引的值，並為 features_list 中存在但 simulated_features 中缺失的索引添加 NaN
        final_series_reindexed = simulated_features.reindex(features_list)

        # 檢查重新索引後是否引入了新的 NaN (理論上不應該，因為第 9 步填充了)
        nans_after_reindex = final_series_reindexed.isnull().sum()
        if nans_after_reindex > 0:
            nan_cols_after_reindex = final_series_reindexed[final_series_reindexed.isna()].index.tolist()
            logging.error(f"!!! CRITICAL: NaNs ({nans_after_reindex}) appeared AFTER reindexing to features_list! Columns: {nan_cols_after_reindex}. This indicates features were missing *before* reindexing. Forcing fill with 0.")
            # 強制用 0 填充所有剩餘的 NaN
            final_series_filled = final_series_reindexed.fillna(0)
        else:
            final_series_filled = final_series_reindexed # No NaNs after reindex

        # 最後長度檢查
        if len(final_series_filled) != len(features_list):
             logging.error(f"CRITICAL: Final length mismatch AFTER reindex! Expected {len(features_list)}, Got {len(final_series_filled)}. Returning None.")
             return None # 如果長度不對，說明有嚴重問題

        # 最後 NaN 檢查
        if final_series_filled.isnull().any().any():
             logging.error("CRITICAL: NaNs STILL present before returning! Returning None.")
             return None # 不應發生

        logging.info(f"Feature simulation complete for {home_team} vs {away_team}. Returning Series with guaranteed index.")
        return final_series_filled

    except Exception as e_final_reindex:
        logging.error(f"CRITICAL Error during final reindex/fill step: {e_final_reindex}", exc_info=True)
        return None # 返回 None 表示失敗

def predict_proba_and_top_n(model_pkg, features_simulated):
    model_fthg = model_pkg.get('FTHG_model'); model_ftag = model_pkg.get('FTAG_model')
    if not model_fthg or not model_ftag: logging.error("模型包不完整"); return None, None

    logging.debug(f"--- Entering predict_proba_and_top_n ---")
    logging.debug(f"Type of features_simulated received: {type(features_simulated)}")
    if isinstance(features_simulated, pd.Series):
        logging.debug(f"Length of received Series: {len(features_simulated)}")
        # logging.debug(f"Index of received Series: {features_simulated.index.tolist()}") # Can be long

    model_feature_names = None # Initialize

    try:
        # --- Get Expected Features from Model ---
        try:
            if hasattr(model_fthg, 'feature_names_in_'): model_feature_names = list(model_fthg.feature_names_in_)
            elif XGBOOST_INSTALLED and isinstance(model_fthg, xgb.XGBModel) and hasattr(model_fthg.get_booster(), 'feature_names'): model_feature_names = model_fthg.get_booster().feature_names
            if model_feature_names is None: raise ValueError("Could not retrieve feature names from model.")
            logging.debug(f"Model expects {len(model_feature_names)} features.")
            # logging.debug(f"Model expected features: {model_feature_names}") # Can be long
        except Exception as e_get_names:
             logging.error(f"Error getting feature names from model: {e_get_names}. Cannot proceed.")
             return None, None

        # --- Input Validation and Preparation ---
        if not isinstance(features_simulated, pd.Series):
            logging.error(f"CRITICAL: Expected features_simulated to be a pandas Series, but got {type(features_simulated)}")
            return None, None

        # *** Explicit Comparison Before Conversion ***
        input_features_set = set(features_simulated.index)
        model_features_set = set(model_feature_names)

        if input_features_set != model_features_set:
            missing_expected = model_features_set - input_features_set
            extra_input = input_features_set - model_features_set
            logging.error("CRITICAL: Feature mismatch DETECTED BEFORE DataFrame conversion!")
            logging.error(f"Input Series Length: {len(features_simulated)}")
            logging.error(f"Model Expected Length: {len(model_feature_names)}")
            if missing_expected:
                logging.error(f"Input Series is MISSING features expected by model: {missing_expected}")
            if extra_input:
                 logging.error(f"Input Series has EXTRA features not expected by model: {extra_input}")
            # Even if simulate_features fixed it, let's see the state here
            return None, None # Fail here if mismatch is detected

        # --- Convert to DataFrame and Reindex (Should be redundant if check above passes, but keep for safety) ---
        try:
            # Convert Series to DataFrame, index becomes columns if not specified
            X_pred = pd.DataFrame([features_simulated])
            # Ensure columns match model's expectation *exactly* including order
            X_pred = X_pred.reindex(columns=model_feature_names)
            logging.debug(f"Input data prepared for prediction. Shape: {X_pred.shape}")
            # logging.debug(f"Columns in X_pred for prediction: {list(X_pred.columns)}")
        except Exception as e_reindex:
             logging.error(f"Error converting Series to DataFrame or reindexing: {e_reindex}")
             return None, None

        # Final NaN check before prediction
        if X_pred.isnull().any().any():
             nan_cols_pred = X_pred.columns[X_pred.isnull().any()].tolist()
             logging.error(f"NaNs found in X_pred immediately before prediction! Columns: {nan_cols_pred}. Filling with 0.")
             X_pred = X_pred.fillna(0)

        # --- Perform Prediction ---
        logging.debug("Performing predict_proba...")
        # Add try-except specifically around predict_proba
        try:
            pred_probs_fthg = model_fthg.predict_proba(X_pred)[0]
            pred_probs_ftag = model_ftag.predict_proba(X_pred)[0]
        except ValueError as ve_predict:
             logging.error(f"ValueError during predict_proba: {ve_predict}")
             logging.error(f"Input data columns causing error: {list(X_pred.columns)}") # Log columns again
             import traceback; traceback.print_exc();
             return None, None
        except Exception as e_predict:
             logging.error(f"Exception during predict_proba: {e_predict}")
             import traceback; traceback.print_exc();
             return None, None

        logging.debug(f"Predicted prob shapes: FTHG={pred_probs_fthg.shape}, FTAG={pred_probs_ftag.shape}")

        # --- Combine Probabilities & Post-processing ---
        # (Code identical to previous version)
        max_goals = config.CLASSIFICATION_MAX_GOALS; num_classes = max_goals + 1
        if len(pred_probs_fthg) != num_classes or len(pred_probs_ftag) != num_classes:
             logging.error(f"Predicted probability array length mismatch! Expected {num_classes}, Got FTHG={len(pred_probs_fthg)}, FTAG={len(pred_probs_ftag)}")
             return None, None
        possible_scores = list(product(range(num_classes), range(num_classes)))
        score_labels = [f"{h}-{a}" for h, a in possible_scores]
        score_probs = {}
        for score_idx, (i, j) in enumerate(possible_scores):
             p_hg = pred_probs_fthg[i]; p_ag = pred_probs_ftag[j]
             score_probs[score_labels[score_idx]] = p_hg * p_ag
        probs_series = pd.Series(score_probs, dtype=np.float64)
        total_prob_before_norm = probs_series.sum()
        if total_prob_before_norm > 1e-9: probs_series = probs_series / total_prob_before_norm
        else: probs_series = pd.Series(1.0 / len(score_labels), index=score_labels)
        if '1-1' in probs_series.index and hasattr(config, 'CORRECT_1_1_PROB_FACTOR') and config.CORRECT_1_1_PROB_FACTOR < 1.0:
            probs_series['1-1'] = probs_series['1-1'] * config.CORRECT_1_1_PROB_FACTOR
            total_prob_after_corr = probs_series.sum()
            if total_prob_after_corr > 1e-9: probs_series = probs_series / total_prob_after_corr
            else: probs_series = pd.Series(1.0 / len(score_labels), index=score_labels)
        top_n = config.TOP_N_SCORES; top_n_scores = probs_series.sort_values(ascending=False).head(top_n)
        logging.debug(f"Top {top_n} scores predicted.")
        return probs_series, top_n_scores

    # --- Exception Handling ---
    except Exception as e:
        logging.error(f"Unexpected error in predict_proba_and_top_n: {e}");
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