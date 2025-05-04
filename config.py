# config.py (最終修復版 - 包含 LEAGUE_MEAN_STATS, 無特徵篩選配置)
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
# *** 添加聯賽平均值字典 ***
# !!! NOTE: These are EXAMPLE values. Calculate them from your actual data! !!!
LEAGUE_MEAN_STATS = {
    # Main Stats (Example values)
    'FTHG': 1.45, 'FTAG': 1.15, 'HTHG': 0.65, 'HTAG': 0.50,
    'HS': 13.0, 'AS': 11.5, 'HST': 5.0, 'AST': 4.0,
    'HC': 6.0, 'AC': 5.0, 'HF': 11.0, 'AF': 11.5,
    'HY': 1.9, 'AY': 2.1, 'HR': 0.07, 'AR': 0.09,
    # Example Odds Means (highly dependent on league/time period)
    'B365H': 2.7, 'B365D': 3.5, 'B365A': 3.1
}
INF_FILL_STRATEGY = 'median' # 'median' or 'mean' for filling Inf after calculation
CHECK_SCORE_DISTRIBUTION = True
CHECK_SEASON_DISTRIBUTION = True
# Threshold for warning if specific score frequency in train set is too low
MIN_SCORE_FREQ_THRESHOLD = {'0-0': 0.05, '1-0': 0.05, '0-1': 0.05, '1-1': 0.08} # Example thresholds

# --- 中缺失值處理 (Plan Step 2 - 與上次相同) ---
HIGH_MISSING_ODDS_COLS_TO_REMOVE = [
    # List based on previous analysis, adjust if needed
    'LBH', 'LBD', 'LBA', 'BbMxAHA', 'BbAvAHH', 'BbMxAHH', 'BbAHh', 'BbAH', 'BbAvAHA',
    'BbMxH', 'BbAvH', 'BbMxD', 'BbAvD', 'BbMxA', 'BbAvA', 'BbMx>2.5', 'BbMx<2.5',
    'BbAv>2.5', 'BbAv<2.5', 'Bb1X2', 'BbOU'
]
MEDIUM_MISSING_COLS_FOR_ROW_REMOVAL = [
    # Columns where missing rows might be dropped if total rows remain high
    'PSH', 'PSD', 'PSA', 'PSCH', 'PSCA', 'PSCD', # Betting odds often missing together
    'HS', 'HST', 'AS', 'AST', 'HC', 'AC', 'HF', 'AF' # Core match stats
]
MIN_ROWS_THRESHOLD_AFTER_CLEANING = 20000 # Minimum rows to keep after potential row removal
# If row count drops below threshold, these stats are prioritized for imputation later
CORE_STATS_COLS_TO_KEEP_IF_LOW_ROWS = ['HST', 'AST', 'HS', 'AS', 'HC', 'AC']
# If row count drops below threshold, rows missing these stats are still dropped
COLS_TO_DROP_ROWS_IF_LOW_ROWS = ['PSH', 'PSD', 'PSA', 'PSCH', 'PSCA', 'PSCD', 'HF', 'AF']

# --- 特徵工程 (Plan Step 3) ---
FEATURES_FOR_ROLLING = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR', 'HTHG', 'HTAG']
ROLLING_WINDOW_SIZE = 5
IMPUTATION_STRATEGY_MEDIUM_MISSING = 'league_mean' # How to fill NaNs identified in Step 2 (if CORE_STATS_COLS_TO_KEEP_IF_LOW_ROWS logic triggers)
H2H_MIN_GAMES_FOR_STATS = 3
H2H_FILL_AVG_GOALS_H = LEAGUE_MEAN_STATS.get('FTHG', 1.4) # Use league avg as fill value
H2H_FILL_AVG_GOALS_A = LEAGUE_MEAN_STATS.get('FTAG', 1.2)
H2H_FILL_FREQ = 0.0 # Default frequency for scores if not enough H2H games
H2H_FILL_MODE = '1-1' # Default H2H mode score
H2H_FILL_DRAW_RATIO = 0.25 # Default H2H draw ratio
LONG_TERM_STATS_MIN_GAMES = 10 # Min games for expanding window stats
# Thresholds for opponent strength adjustments
SIMILAR_TEAM_ODDS_THRESHOLD_STRONG = 2.0 # Away odds <= this -> strong opponent
SIMILAR_TEAM_ODDS_THRESHOLD_WEAK = 3.5 # Away odds >= this -> weak opponent
# Factors for adjusting stats based on opponent strength in simulation
OPPONENT_STRENGTH_ADJUST_FACTOR_STRONG = 0.9 # Reduce home stats slightly vs strong opp
OPPONENT_STRENGTH_ADJUST_FACTOR_WEAK = 1.1 # Increase home stats slightly vs weak opp
# H2H fallback weights (currently not used in simulate_features, but kept for potential use)
H2H_FALLBACK_HOME_WEIGHT = 0.6
H2H_FALLBACK_AWAY_WEIGHT = 0.4
# H2H Score Mode Encoding Map (Map common scores to integers)
score_mode_map = {'1-1':1,'1-0':2,'2-1':3,'0-0':4,'0-1':5,'2-0':6,'1-2':7,'2-2':8,'3-0':9,'3-1':10,'0-2':11, 'default': 0}
# Missing Probability Filling Config
FILL_PROB_WITH_DEFAULT = True # Fill missing B365 probabilities with defaults?
# Default probabilities calculated from league average odds
DEFAULT_PROB_H = 1.0 / LEAGUE_MEAN_STATS.get('B365H', 2.5)
DEFAULT_PROB_D = 1.0 / LEAGUE_MEAN_STATS.get('B365D', 3.5)
DEFAULT_PROB_A = 1.0 / LEAGUE_MEAN_STATS.get('B365A', 3.0)

# --- Feature Selection Config (COMMENTED OUT - Not Used) ---
# POST_ENGINEERING_CORR_THRESHOLD = 0.8 # Correlation threshold for feature removal
# FEATURE_SELECTION_METHOD = 'xgboost' # Method ('xgboost' or 'randomforest')
# N_FEATURES_FINAL = 35 # Target number of features after selection

# --- 數據平衡 (Plan Step 3 - 新計劃) ---
APPLY_DATA_BALANCING = True # Enable/disable balancing
BALANCING_METHOD = 'sample_weight' # 'smote' or 'sample_weight'
# SMOTE Config (only relevant if BALANCING_METHOD='smote')
SMOTE_K_NEIGHBORS = 5 # k value for SMOTE
# Example SMOTE strategy: oversample minority classes (needs specific class labels/scores)
# SMOTE_SAMPLING_STRATEGY = { '0-0': 5000, '1-0': 4000, '0-1': 4000 } # Needs adjustment based on actual data
# Sample Weighting Config (only relevant if BALANCING_METHOD='sample_weight')
# Assign higher weights to less frequent scores, lower to common ones
SCORE_WEIGHTS = {
    '0-0': 1.5, '1-0': 1.2, '0-1': 1.2, '2-0': 1.1, '0-2': 1.1,
    '1-1': 0.8, # Down-weight common 1-1 score
    '2-1': 1.0, '1-2': 1.0, '2-2': 1.1,
    '3-0': 1.3, '0-3': 1.3, '3-1': 1.2, '1-3': 1.2,
    'default': 1.0 # Default weight for scores not listed
}

# --- 模型改進與信心值生成 (Plan Step 4 - 新計劃) ---
TEST_SPLIT_DATE = '2023-01-01' # Date to split train/test data
MODEL_TYPE = 'xgboost_classifier' # Default model type to train/optimize
MODELS_TO_TRAIN = ['xgboost_classifier'] # List of model types to actually train
MODEL_TO_OPTIMIZE = 'xgboost_classifier' # Which model in MODELS_TO_TRAIN should be optimized
CV_FOLDS = 5 # Number of folds for TimeSeriesSplit cross-validation during optimization
N_ITER_RANDOM_SEARCH = 30 # Number of parameter combinations to try in RandomizedSearchCV
# Hyperparameter Grids (Ensure these are dictionaries)
XGB_CLASSIFIER_PARAM_GRID = {
    'learning_rate': [0.01, 0.03, 0.05, 0.07],
    'max_depth': [3, 4, 5],
    'n_estimators': [200, 400, 600, 800],
    'subsample': [0.6, 0.7, 0.8],
    'colsample_bytree': [0.6, 0.7, 0.8],
    'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.01, 0.1], # L1 regularization
    'reg_lambda': [0.1, 1, 5]   # L2 regularization
}
# Add RF_CLASSIFIER_PARAM_GRID if RandomForest is in MODELS_TO_TRAIN and needs optimization
# RF_CLASSIFIER_PARAM_GRID = { ... }

# Post-processing and Evaluation
TOP_N_SCORES = 5 # How many top score predictions to generate/evaluate
MIN_PROB_SUM_FOR_TOPN = 0.5 # Minimum probability sum required for Top N (currently not enforced in code)
CORRECT_1_1_PROB_FACTOR = 0.9 # Factor to multiply 1-1 probability by (must be < 1.0)
# Ensemble Config (Currently not implemented in main pipeline)
ENABLE_ENSEMBLE = False
POISSON_FEATURES = ['HST', 'AST', 'H2H_Score_Freq_0_0', 'B365D_Prob'] # Example features for a Poisson model
ENSEMBLE_WEIGHTS = {'xgboost_classifier': 0.7, 'poisson': 0.3} # Example weights

# --- 驗證腳本配置 ---
VALIDATION_START_DATE = '2024-01-01' # Start date for future-like validation
# Odds columns assumed available PRE-MATCH for simulation/validation
ODDS_AVAILABLE_PREMATCH = ['B365H', 'B365D', 'B365A'] # Critical odds for simulation logic

# --- 其他 ---
RANDOM_SEED = 42 # Seed for reproducibility
FILL_ROLLING_STATS_WITH_LONG_TERM = True # True: Use long-term stats to fill NaN rolling stats; False: Use global median/0
FILL_STATS_WITH_GLOBAL_MEAN = True # True: Use global mean/median as final fallback for NaN stats; False: Leave as NaN (not recommended for models)