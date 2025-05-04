# feature_selector.py
# NOTE: This file is currently NOT used in the main pipeline as feature selection is bypassed.
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt
import logging
try:
    from config import (TARGET_COLS, RANDOM_SEED,
                    # Configurations below are not used if this script is bypassed
                    CORR_TARGET_THRESHOLD, CORR_FEATURE_THRESHOLD,
                    N_FEATURES_MI, N_FEATURES_MODEL, PRELIM_N_FEATURES_TARGET,
                    DOMAIN_KEEP, DOMAIN_MAYBE_REMOVE, DOMAIN_REDUNDANT_ODDS
                    )
except ImportError:
     logging.error("Failed to import config for feature_selector. Using defaults.")
     # Define defaults if config fails
     TARGET_COLS=['FTHG','FTAG']; RANDOM_SEED=42; CORR_TARGET_THRESHOLD=0.05; CORR_FEATURE_THRESHOLD=0.8
     N_FEATURES_MI=50; N_FEATURES_MODEL=50; PRELIM_N_FEATURES_TARGET=40
     DOMAIN_KEEP=[]; DOMAIN_MAYBE_REMOVE=[]; DOMAIN_REDUNDANT_ODDS=[]


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def _encode_categoricals(df, cols_to_encode):
    """Encodes categorical features using Label Encoding for selection purposes."""
    df_encoded = df.copy()
    encoders = {}
    for col in cols_to_encode:
        if col in df_encoded.columns and df_encoded[col].dtype == 'object':
            # Handle potential NaNs before encoding
            df_encoded[col] = df_encoded[col].fillna('Unknown')
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col])
            encoders[col] = le # Store encoder if needed later
            logging.info(f"Label encoded column: {col}")
    return df_encoded, encoders

def _select_by_correlation(X, y, target_cols, threshold_target, threshold_feature):
    """Selects features based on correlation with target and removes multicollinear features."""
    selected_features = set()
    candidate_features = X.columns.tolist()

    logging.info(f"Correlation Analysis: Target Threshold={threshold_target}, Feature Threshold={threshold_feature}")

    # 1. Correlation with Targets
    correlations_target = pd.DataFrame()
    for target in target_cols:
        if target in y.columns:
            try:
                correlations_target[target] = X.corrwith(y[target])
            except Exception as e:
                 logging.warning(f"Could not calculate correlation for target {target}: {e}")
                 correlations_target[target] = 0 # Assign 0 correlation on error

    # Handle case where no correlations could be calculated
    if correlations_target.empty:
         logging.error("Could not calculate any target correlations.")
         return [], pd.DataFrame()

    correlations_target['AbsMax'] = correlations_target.abs().max(axis=1)

    # Select features with absolute correlation above threshold with *any* target
    initial_selection = correlations_target[correlations_target['AbsMax'] >= threshold_target].index.tolist()
    logging.info(f"Found {len(initial_selection)} features with abs correlation >= {threshold_target} with targets.")

    if not initial_selection:
        logging.warning("No features met the target correlation threshold.")
        return [], correlations_target # Return empty list and correlation matrix

    # 2. Check for Multicollinearity among selected features
    try:
        corr_matrix = X[initial_selection].corr().abs()
    except Exception as e:
         logging.error(f"Could not calculate correlation matrix for initial selection: {e}")
         # Return the initial selection without multicollinearity check if matrix fails
         return initial_selection, correlations_target

    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Find features with correlation greater than threshold_feature
    to_drop = set()
    processed_pairs = set() # To avoid redundant checks

    for col in upper_tri.columns:
        high_corr_features = upper_tri.index[upper_tri[col] > threshold_feature].tolist()
        for feature2 in high_corr_features:
            # Ensure we haven't processed this pair already (e.g., (A,B) vs (B,A))
            pair = tuple(sorted((col, feature2)))
            if pair in processed_pairs:
                continue
            processed_pairs.add(pair)

            # Decide which feature to drop - strategy: drop the one with lower avg corr with targets
            competing_features = [col, feature2]
            try:
                target_corr_sum = correlations_target.loc[competing_features]['AbsMax']
                feature_to_keep = target_corr_sum.idxmax()
                feature_to_drop = col if feature_to_keep == feature2 else feature2
                # Only add if not already marked to be dropped (avoid double counting/conflicts)
                if feature_to_drop not in to_drop:
                    to_drop.add(feature_to_drop)
                    #logging.debug(f"High corr group: {competing_features}. Kept: {feature_to_keep}. Marked to drop: {feature_to_drop}")
            except KeyError as e:
                logging.warning(f"Could not find correlation for feature {e} in correlations_target. Skipping pair {pair}.")
            except Exception as e_drop:
                 logging.warning(f"Error deciding which feature to drop for pair {pair}: {e_drop}. Skipping.")


    selected_features_corr = [f for f in initial_selection if f not in to_drop]
    logging.info(f"Removed {len(to_drop)} features due to multicollinearity (>{threshold_feature}). Kept {len(selected_features_corr)}.")
    # print("Dropped due to multicollinearity:", sorted(list(to_drop))) # Debugging

    return selected_features_corr, corr_matrix # Return selected list and matrix for inspection

def _select_by_mutual_info(X, y, target_cols, n_features):
    """Selects features based on Mutual Information with targets."""
    logging.info(f"Mutual Information Analysis: Selecting top {n_features} features.")
    mi_scores = pd.DataFrame()
    features = X.columns.tolist()

    # Ensure X and y have compatible indices and no NaNs in y
    common_idx = X.index.intersection(y.index)
    X_aligned = X.loc[common_idx]
    y_aligned = y.loc[common_idx]
    y_aligned = y_aligned.dropna(subset=target_cols) # Drop rows with NaN targets
    X_aligned = X_aligned.loc[y_aligned.index] # Realign X after dropping NaN targets

    if X_aligned.empty:
        logging.error("No data remaining after aligning X and y for MI.")
        return [], pd.DataFrame()

    for target in target_cols:
        if target in y_aligned.columns:
            try:
                # Ensure y[target] is 1d
                y_target = y_aligned[target]
                if y_target.isnull().any():
                     logging.warning(f"NaNs found in target {target} even after dropna? Skipping MI.")
                     mi_scores[target] = 0
                     continue

                mi = mutual_info_regression(X_aligned, y_target, random_state=RANDOM_SEED)
                mi_scores[target] = pd.Series(mi, index=features)
            except ValueError as ve:
                logging.error(f"ValueError calculating MI for target {target}: {ve}. Check data types/shapes.")
                mi_scores[target] = 0 # Assign zero score on error
            except Exception as e:
                 logging.error(f"Error calculating MI for target {target}: {e}")
                 mi_scores[target] = 0 # Assign zero score on error

    if mi_scores.empty:
        logging.error("Could not calculate any MI scores.")
        return [], pd.DataFrame()

    mi_scores['MaxMI'] = mi_scores.max(axis=1)
    mi_scores = mi_scores.sort_values('MaxMI', ascending=False)

    selected_features_mi = mi_scores.head(n_features).index.tolist()
    logging.info(f"Top {len(selected_features_mi)} features selected by Mutual Information.")
    return selected_features_mi, mi_scores

def _select_by_model_importance(X, y, target_cols, n_features):
    """Selects features based on importance from a simple RandomForest model."""
    logging.info(f"Model Importance Analysis (RandomForest): Selecting top {n_features} features.")
    importances = pd.DataFrame(index=X.columns)

    # Ensure X and y have compatible indices and no NaNs in y
    common_idx = X.index.intersection(y.index)
    X_aligned = X.loc[common_idx]
    y_aligned = y.loc[common_idx]
    y_aligned = y_aligned.dropna(subset=target_cols) # Drop rows with NaN targets
    X_aligned = X_aligned.loc[y_aligned.index] # Realign X after dropping NaN targets

    if X_aligned.empty:
        logging.error("No data remaining after aligning X and y for Model Importance.")
        return [], pd.DataFrame()


    for target in target_cols:
        if target in y_aligned.columns:
            try:
                # Ensure y[target] is 1d
                y_target = y_aligned[target]
                if y_target.isnull().any():
                     logging.warning(f"NaNs found in target {target} even after dropna? Skipping RF Importance.")
                     importances[target] = 0
                     continue

                # Simple RF model
                rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1)
                rf.fit(X_aligned, y_target)
                importances[target] = rf.feature_importances_
            except ValueError as ve:
                logging.error(f"ValueError training RF for target {target}: {ve}. Check data types/shapes.")
                importances[target] = 0
            except Exception as e:
                 logging.error(f"Error training RF for target {target}: {e}")
                 importances[target] = 0

    if importances.empty:
        logging.error("Could not calculate any model importances.")
        return [], pd.DataFrame()


    importances['MaxImportance'] = importances.max(axis=1)
    importances = importances.sort_values('MaxImportance', ascending=False)

    selected_features_model = importances.head(n_features).index.tolist()
    logging.info(f"Top {len(selected_features_model)} features selected by Model Importance.")
    return selected_features_model, importances

def _apply_domain_knowledge(current_selection, all_features):
    """Applies domain knowledge rules: forces keeping/removing specific features."""
    logging.info("Applying Domain Knowledge Rules...")
    final_selection = set(current_selection)
    original_count = len(final_selection)

    # Force keep features
    kept_by_domain = 0
    for feature in DOMAIN_KEEP:
        if feature in all_features and feature not in final_selection:
            final_selection.add(feature)
            kept_by_domain += 1
    if kept_by_domain > 0:
        logging.info(f"Forced keeping {kept_by_domain} features based on DOMAIN_KEEP.")

    # Remove specific redundant/low-value features (if they are still in the set)
    removed_by_domain = 0
    # Redundant Odds
    redundant_odds_to_remove = [f for f in DOMAIN_REDUNDANT_ODDS if f in final_selection]
    if redundant_odds_to_remove:
        final_selection -= set(redundant_odds_to_remove)
        removed_by_domain += len(redundant_odds_to_remove)
        logging.info(f"Removed {len(redundant_odds_to_remove)} redundant odds features: {redundant_odds_to_remove}")

    # Other low value features
    maybe_remove = [f for f in DOMAIN_MAYBE_REMOVE if f in final_selection]
    if maybe_remove:
         # Decide if removing: maybe only if list is still large?
         # Using PRELIM_N_FEATURES_TARGET as a reference point
         if len(final_selection) > PRELIM_N_FEATURES_TARGET + len(maybe_remove): # Only remove if we have 'excess' features
             final_selection -= set(maybe_remove)
             removed_by_domain += len(maybe_remove)
             logging.info(f"Removed {len(maybe_remove)} low-value features (DOMAIN_MAYBE_REMOVE): {maybe_remove}")

    if removed_by_domain > 0:
         logging.info(f"Removed total {removed_by_domain} features based on domain rules.")

    return sorted(list(final_selection))


def select_preliminary_features(df, target_cols=TARGET_COLS, n_target_features=PRELIM_N_FEATURES_TARGET):
    """
    Performs preliminary feature selection using multiple methods.
    Returns the list of selected feature names.
    NOTE: This function is not currently called in the main pipeline.
    """
    logging.info("--- Starting Preliminary Feature Selection (Currently Bypassed) ---")

    # Identify potential feature columns (numeric types)
    potential_features = df.select_dtypes(include=np.number).columns.tolist()
    # Exclude target columns and any ID columns (case-insensitive check for 'ID')
    potential_features = [f for f in potential_features if f not in target_cols and 'ID' not in f.upper()]

    # Handle categorical features if any exist and are intended as features (e.g., Referee)
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    # Define which categorical columns should be treated as features
    categorical_features_to_encode = [f for f in categorical_cols if f in ['Referee']] # Example: only encode Referee

    if not potential_features and not categorical_features_to_encode:
        logging.error("No potential numeric or specified categorical features found for selection.")
        return []

    # Separate numeric and categorical features for processing
    X_numeric = df[potential_features].copy()
    X_categorical = df[categorical_features_to_encode].copy() if categorical_features_to_encode else pd.DataFrame()
    y = df[target_cols].copy()


    # --- Preprocessing for Selection ---
    # 1. Impute missing values in numeric features (essential for MI and models)
    # Use median imputation for simplicity during selection
    numeric_cols_with_na = X_numeric.isnull().sum()
    cols_to_impute = numeric_cols_with_na[numeric_cols_with_na > 0].index.tolist()
    if cols_to_impute:
        logging.info(f"Imputing NaNs in {len(cols_to_impute)} numeric feature columns using median for selection.")
        X_numeric[cols_to_impute] = X_numeric[cols_to_impute].fillna(X_numeric[cols_to_impute].median())
    # Ensure no NaNs remain in numeric features
    if X_numeric.isnull().sum().sum() > 0:
         logging.warning(f"NaNs still present after imputation in numeric X: {X_numeric.isnull().sum()[X_numeric.isnull().sum()>0]}. Filling with 0.")
         X_numeric = X_numeric.fillna(0)


    # 2. Encode Categoricals
    X_cat_encoded = pd.DataFrame()
    if not X_categorical.empty:
        X_cat_encoded, _ = _encode_categoricals(X_categorical, categorical_features_to_encode)
        # Update the list of potential features after encoding
        potential_features = potential_features + X_cat_encoded.columns.tolist()


    # 3. Combine processed features
    X_processed = pd.concat([X_numeric, X_cat_encoded], axis=1)
    # Ensure alignment before proceeding
    common_idx_pre = X_processed.index.intersection(y.index)
    X_processed = X_processed.loc[common_idx_pre]
    y = y.loc[common_idx_pre]


    # --- Run Selection Methods ---
    # 1. Correlation Analysis
    selected_corr, corr_mat = _select_by_correlation(X_processed, y, target_cols, CORR_TARGET_THRESHOLD, CORR_FEATURE_THRESHOLD)

    # 2. Mutual Information
    selected_mi, mi_scores = _select_by_mutual_info(X_processed, y, target_cols, N_FEATURES_MI)

    # 3. Model Importance
    selected_model, importances = _select_by_model_importance(X_processed, y, target_cols, N_FEATURES_MODEL)

    # --- Combine Results ---
    # Strategy: Take the union of features selected by MI and Model Importance,
    # then filter this union using correlation checks and domain knowledge.
    # Also include features selected purely by target correlation if they weren't picked by MI/Model
    combined_set = set(selected_mi) | set(selected_model) | set(selected_corr)
    logging.info(f"Union of Correlation, MI, and Model Importance selection: {len(combined_set)} features.")

    # Filter combined set by multicollinearity again
    selected_features_intermediate = list(combined_set)
    if selected_features_intermediate:
        try:
            corr_matrix_interim = X_processed[selected_features_intermediate].corr().abs()
        except Exception as e:
             logging.error(f"Could not calculate correlation matrix for intermediate selection: {e}")
             corr_matrix_interim = None # Proceed without this check if it fails

        if corr_matrix_interim is not None:
            upper_tri_interim = corr_matrix_interim.where(np.triu(np.ones(corr_matrix_interim.shape), k=1).astype(bool))
            to_drop_interim = set()
            processed_pairs_interim = set()

            # Combine MI and Importance scores for tie-breaking
            scores = pd.DataFrame()
            if not mi_scores.empty: scores['MI'] = mi_scores['MaxMI']
            if not importances.empty: scores['Importance'] = importances['MaxImportance']
            if not scores.empty:
                scores['Combined'] = scores.max(axis=1) # Use max of MI/Importance
            else:
                 # Fallback: use correlation with target if scores unavailable
                 if not corr_mat.empty and isinstance(corr_mat, pd.DataFrame) and 'AbsMax' in corr_mat.columns:
                      scores['Combined'] = corr_mat['AbsMax']
                 else: # Absolute fallback: alphabetical order
                      scores['Combined'] = 0


            for col in upper_tri_interim.columns:
                high_corr_features = upper_tri_interim.index[upper_tri_interim[col] > CORR_FEATURE_THRESHOLD].tolist()
                for feature2 in high_corr_features:
                     pair = tuple(sorted((col, feature2)))
                     if pair in processed_pairs_interim: continue
                     processed_pairs_interim.add(pair)

                     competing = [col, feature2]
                     try:
                          scores_competing = scores.loc[competing, 'Combined'].fillna(0)
                          # Handle potential ties (e.g., keep first alphabetically)
                          if scores_competing.nunique() < 2:
                              keep = sorted(competing)[0] # Keep first alphabetically on tie
                          else:
                              keep = scores_competing.idxmax()
                          drop = col if keep == feature2 else feature2
                          if drop not in to_drop_interim: to_drop_interim.add(drop)
                     except KeyError as e:
                          logging.warning(f"Could not find score for feature {e}. Skipping pair {pair}.")
                     except Exception as e_drop_int:
                          logging.warning(f"Error deciding which feature to drop for pair {pair}: {e_drop_int}. Skipping.")


            selected_features_interim_filtered = [f for f in selected_features_intermediate if f not in to_drop_interim]
            logging.info(f"Filtered combined set for multicollinearity: {len(selected_features_interim_filtered)} features remain.")
        else:
             selected_features_interim_filtered = selected_features_intermediate # Keep all if corr matrix failed
    else:
        selected_features_interim_filtered = []


    # --- Apply Domain Knowledge ---
    # Use all features available in X_processed as the reference
    final_selected_features = _apply_domain_knowledge(selected_features_interim_filtered, X_processed.columns.tolist())

    # --- Final Truncation (if needed) ---
    if len(final_selected_features) > n_target_features:
        logging.warning(f"Selection resulted in {len(final_selected_features)} features, exceeding target {n_target_features}.")
        # Strategy: Truncate based on combined score (e.g., normalized MI + Importance)
        if not scores.empty and 'Combined' in scores.columns:
            scores_final = scores.reindex(final_selected_features)['Combined'].fillna(0)
            final_selected_features = scores_final.sort_values(ascending=False).head(n_target_features).index.tolist()
            logging.info(f"Truncated to top {len(final_selected_features)} features based on combined MI/Importance/Corr.")
        else:
             # Fallback truncation (e.g., random sample or just first N)
             logging.warning("No scores available for truncation, taking first N features.")
             final_selected_features = final_selected_features[:n_target_features]


    logging.info(f"--- Preliminary Feature Selection Complete ---")
    logging.info(f"Selected {len(final_selected_features)} features:")
    logging.info(f"{final_selected_features}")

    # --- Save diagnostic info (optional) ---
    # output_dir = 'output'
    # if not os.path.exists(output_dir): os.makedirs(output_dir)
    # if isinstance(corr_mat, pd.DataFrame): corr_mat.to_csv(os.path.join(output_dir,'correlation_matrix.csv'))
    # if not mi_scores.empty: mi_scores.to_csv(os.path.join(output_dir,'mi_scores.csv'))
    # if not importances.empty: importances.to_csv(os.path.join(output_dir,'model_importances.csv'))

    return final_selected_features

if __name__ == '__main__':
    # Example Usage (assuming data loading and feature generation are done)
    print("Feature Selector script is defined but not run directly by the main pipeline in the current configuration.")
    # import config # Ensure config is accessible
    # # Import necessary functions if run standalone
    # # from data_loader import load_and_merge_data
    # # from feature_generator import generate_features # Or the function that generates features BEFORE selection
    # # from data_cleaner import handle_missing_values # Or equivalent NaN handling
    #
    # # Load data (replace with actual loading)
    # # raw_data = load_and_merge_data(league_prefix=config.LEAGUE_TO_PROCESS)
    # try:
    #     # Replace with path to your FEATURED data (before final selection)
    #     featured_data = pd.read_csv(config.DATA_WITH_FEATURES_PATH)
    #
    #     # Handle potential infinities if not done before
    #     numeric_cols = featured_data.select_dtypes(include=np.number).columns
    #     featured_data[numeric_cols] = featured_data[numeric_cols].replace([np.inf, -np.inf], np.nan)
    #     # Re-run imputation if infinities were replaced and NaN handling is needed here
    #     # featured_data = handle_missing_values(featured_data, numeric_cols=numeric_cols) # Use your NaN handler
    #
    #     # Select features
    #     selected_features = select_preliminary_features(
    #         featured_data.copy(), # Pass a copy
    #         target_cols=config.TARGET_COLS,
    #         n_target_features=config.PRELIM_N_FEATURES_TARGET
    #     )
    #     print("\nFinal selected features (if run standalone):")
    #     print(selected_features)
    # except FileNotFoundError:
    #      print(f"Error: Data file not found at {config.DATA_WITH_FEATURES_PATH}. Cannot run standalone example.")
    # except Exception as e:
    #      print(f"An error occurred during standalone run: {e}")