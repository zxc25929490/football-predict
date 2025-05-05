# config.py (最終修復版 - 包含 LEAGUE_MEAN_STATS, 添加特徵選擇配置)
import numpy as np
import os

# --- 路徑 ---
DATA_FOLDER = "data"
OUTPUT_FOLDER = "output"
if not os.path.exists(OUTPUT_FOLDER): os.makedirs(OUTPUT_FOLDER)
CLEANED_DATA_LV1_PATH = "cleaned_football_data_lv1.csv" # 第一次清理後的輸出
DATA_QUALITY_CHECKED_PATH = os.path.join(OUTPUT_FOLDER, "data_quality_checked.csv")
FINAL_CLEANED_DATA_OUTPUT_PATH = "final_cleaned_football_data.csv"
DATA_WITH_FEATURES_PATH = os.path.join(OUTPUT_FOLDER, "data_with_all_features_final.csv")
PREDICTIONS_PROB_PATH = os.path.join(OUTPUT_FOLDER, "predictions_probabilities_final.csv")
PREDICTIONS_TOPN_PATH = os.path.join(OUTPUT_FOLDER, "predictions_top_n_scores_final.csv")
VALIDATION_FEATURES_PATH = os.path.join(OUTPUT_FOLDER, "validation_simulated_features_final.csv")
VALIDATION_RESULTS_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_results_final.csv")
VALIDATION_SUMMARY_PATH = os.path.join(OUTPUT_FOLDER, "validation_future_like_summary_final.txt")
QUALITY_REPORT_PATH = os.path.join(OUTPUT_FOLDER, "data_quality_report_final.csv")

# --- 目標變量 & 分類 ---
TARGET_COLS = ['FTHG', 'FTAG']
CLASSIFICATION_MAX_GOALS = 5

# --- 數據質量檢查 (Plan Step 1) ---
EXTREME_HST_THRESHOLD = 30
EXTREME_FTHG_THRESHOLD = 10
EXTREME_FTAG_THRESHOLD = 10
EXTREME_VALUE_CORRECTION_STRATEGY = 'median' # 'remove', 'cap', 'median', 'league_mean'
# !!! NOTE: These are EXAMPLE values. Calculate them from your actual data! !!!
LEAGUE_MEAN_STATS = {
    'FTHG': 1.45, 'FTAG': 1.15, 'HTHG': 0.65, 'HTAG': 0.50,
    'HS': 13.0, 'AS': 11.5, 'HST': 5.0, 'AST': 4.0,
    'HC': 6.0, 'AC': 5.0, 'HF': 11.0, 'AF': 11.5,
    'HY': 1.9, 'AY': 2.1, 'HR': 0.07, 'AR': 0.09,
    'B365H': 2.7, 'B365D': 3.5, 'B365A': 3.1
}
INF_FILL_STRATEGY = 'median'
CHECK_SCORE_DISTRIBUTION = True
CHECK_SEASON_DISTRIBUTION = True
MIN_SCORE_FREQ_THRESHOLD = {'0-0': 0.05, '1-0': 0.05, '0-1': 0.05, '1-1': 0.08}

# --- 中缺失值處理 (Plan Step 2) ---
HIGH_MISSING_ODDS_COLS_TO_REMOVE = [
    'LBH', 'LBD', 'LBA', 'BbMxAHA', 'BbAvAHH', 'BbMxAHH', 'BbAHh', 'BbAH', 'BbAvAHA',
    'BbMxH', 'BbAvH', 'BbMxD', 'BbAvD', 'BbMxA', 'BbAvA', 'BbMx>2.5', 'BbMx<2.5',
    'BbAv>2.5', 'BbAv<2.5', 'Bb1X2', 'BbOU'
]
MEDIUM_MISSING_COLS_FOR_ROW_REMOVAL = [
    'PSH', 'PSD', 'PSA', 'PSCH', 'PSCA', 'PSCD',
    'HS', 'HST', 'AS', 'AST', 'HC', 'AC', 'HF', 'AF'
]
MIN_ROWS_THRESHOLD_AFTER_CLEANING = 20000
CORE_STATS_COLS_TO_KEEP_IF_LOW_ROWS = ['HST', 'AST', 'HS', 'AS', 'HC', 'AC']
COLS_TO_DROP_ROWS_IF_LOW_ROWS = ['PSH', 'PSD', 'PSA', 'PSCH', 'PSCA', 'PSCD', 'HF', 'AF']

# --- 特徵工程 (Plan Step 3) ---
FEATURES_FOR_ROLLING = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR', 'HTHG', 'HTAG']
ROLLING_WINDOW_SIZE = 5
IMPUTATION_STRATEGY_MEDIUM_MISSING = 'league_mean'
H2H_MIN_GAMES_FOR_STATS = 3
H2H_FILL_AVG_GOALS_H = LEAGUE_MEAN_STATS.get('FTHG', 1.4)
H2H_FILL_AVG_GOALS_A = LEAGUE_MEAN_STATS.get('FTAG', 1.2)
H2H_FILL_FREQ = 0.0
H2H_FILL_MODE = '1-1'
H2H_FILL_DRAW_RATIO = 0.25
LONG_TERM_STATS_MIN_GAMES = 10
SIMILAR_TEAM_ODDS_THRESHOLD_STRONG = 2.0
SIMILAR_TEAM_ODDS_THRESHOLD_WEAK = 3.5
OPPONENT_STRENGTH_ADJUST_FACTOR_STRONG = 0.9
OPPONENT_STRENGTH_ADJUST_FACTOR_WEAK = 1.1
H2H_FALLBACK_HOME_WEIGHT = 0.6 # Not currently used in simulation logic
H2H_FALLBACK_AWAY_WEIGHT = 0.4 # Not currently used in simulation logic
score_mode_map = {'1-1':1,'1-0':2,'2-1':3,'0-0':4,'0-1':5,'2-0':6,'1-2':7,'2-2':8,'3-0':9,'3-1':10,'0-2':11, 'default': 0}
FILL_PROB_WITH_DEFAULT = True
DEFAULT_PROB_H = 1.0 / LEAGUE_MEAN_STATS.get('B365H', 2.5)
DEFAULT_PROB_D = 1.0 / LEAGUE_MEAN_STATS.get('B365D', 3.5)
DEFAULT_PROB_A = 1.0 / LEAGUE_MEAN_STATS.get('B365A', 3.0)

# --- Feature Selection Config (AFTER Initial Training) ---
RUN_FEATURE_SELECTION_AFTER_TRAINING = False # Set to True to run importance analysis and save selected list
N_FEATURES_AFTER_IMPORTANCE = 60          # Target number of features to keep based on importance
REDUNDANT_ODDS_TO_CHECK = ['IWH', 'IWD', 'IWA', 'PSH', 'PSD', 'PSA', 'VCH', 'VCD', 'VCA'] # Odds to potentially remove if less important than B365

# --- 數據平衡 (Plan Step 3) ---
APPLY_DATA_BALANCING = True
BALANCING_METHOD = 'sample_weight'
SMOTE_K_NEIGHBORS = 5 # Only used if BALANCING_METHOD='smote'
# SMOTE_SAMPLING_STRATEGY = { ... } # Only used if BALANCING_METHOD='smote'
SCORE_WEIGHTS = {
    '0-0': 1.5, '1-0': 1.2, '0-1': 1.2, '2-0': 1.1, '0-2': 1.1,
    '1-1': 0.8, '2-1': 1.0, '1-2': 1.0, '2-2': 1.1,
    '3-0': 1.3, '0-3': 1.3, '3-1': 1.2, '1-3': 1.2, 'default': 1.0
}

# --- 模型改進與信心值生成 (Plan Step 4) ---
TEST_SPLIT_DATE = '2023-01-01'
MODEL_TYPE = 'xgboost_classifier'
MODELS_TO_TRAIN = ['xgboost_classifier']
MODEL_TO_OPTIMIZE = 'xgboost_classifier' # Model used for importance analysis if selection is enabled
CV_FOLDS = 5
N_ITER_RANDOM_SEARCH = 30
XGB_CLASSIFIER_PARAM_GRID = {
    'learning_rate': [0.01, 0.03, 0.05, 0.07], 'max_depth': [3, 4, 5],
    'n_estimators': [200, 400, 600, 800], 'subsample': [0.6, 0.7, 0.8],
    'colsample_bytree': [0.6, 0.7, 0.8], 'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.01, 0.1], 'reg_lambda': [0.1, 1, 5]
}
TOP_N_SCORES = 5
MIN_PROB_SUM_FOR_TOPN = 0.5 # Currently informational, not enforced
CORRECT_1_1_PROB_FACTOR = 0.9
ENABLE_ENSEMBLE = False
POISSON_FEATURES = ['HST', 'AST', 'H2H_Score_Freq_0_0', 'B365D_Prob']
ENSEMBLE_WEIGHTS = {'xgboost_classifier': 0.7, 'poisson': 0.3}

# --- 驗證腳本配置 ---
VALIDATION_START_DATE = '2024-01-01'
ODDS_AVAILABLE_PREMATCH = ['B365H', 'B365D', 'B365A']

# --- 其他 ---
RANDOM_SEED = 42
FILL_ROLLING_STATS_WITH_LONG_TERM = True
FILL_STATS_WITH_GLOBAL_MEAN = True