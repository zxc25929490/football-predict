# data_loader.py
import os
import pandas as pd
from glob import glob
import logging
from config import DATA_FOLDER, TARGET_COLS, ALL_ODDS_COLS, BASIC_STATS_COLS, OTHER_BASIC_COLS
import config
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def add_match_id(df):
    """Adds a unique identifier for each match."""
    # Ensure date is string for concatenation if not already
    df['MatchID'] = df['Date'].astype(str) + '_' + df['HomeTeam'] + '_' + df['AwayTeam']
    return df

def standardize_date(df, date_col='Date'):
    """Converts date column to datetime objects, handling potential errors."""
    try:
        df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors='coerce') # Assuming DD/MM/YY or similar
    except ValueError:
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce') # Try default format
        except Exception as e:
            logging.error(f"Could not parse date column {date_col}: {e}")
            # Handle error appropriately, e.g., drop rows or fill with NaT
            df = df.dropna(subset=[date_col])
    return df

def standardize_team_names(df):
    """Placeholder for team name standardization (can be complex)."""
    # Example: df['HomeTeam'] = df['HomeTeam'].str.replace('Man United', 'Manchester United')
    # This often requires a predefined mapping or fuzzy matching logic.
    logging.info("Team name standardization placeholder - implement if needed.")
    return df

def clean_numeric_columns(df, columns):
    """Converts specified columns to numeric, coercing errors."""
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def load_and_merge_data(data_folder=DATA_FOLDER, league_prefix="EC"):
    """Loads all CSV files for a specific league, merges, and performs initial cleaning."""
    all_files = glob(os.path.join(data_folder, f"{league_prefix}*.csv"))
    if not all_files:
        logging.error(f"No CSV files found in '{data_folder}' with prefix '{league_prefix}'.")
        return None

    df_list = []
    logging.info(f"Found {len(all_files)} files to load.")
    for f in all_files:
        try:
            df_temp = pd.read_csv(f, encoding='ISO-8859-1') # Try common encoding for older files
            # Select only potentially relevant columns early to reduce memory usage
            relevant_cols = ['Div', 'Date', 'HomeTeam', 'AwayTeam'] + TARGET_COLS + \
                            BASIC_STATS_COLS + ALL_ODDS_COLS + OTHER_BASIC_COLS
            # Keep only columns that actually exist in the CSV
            cols_to_keep = [col for col in relevant_cols if col in df_temp.columns]
            df_temp = df_temp[cols_to_keep]
            df_list.append(df_temp)
            logging.info(f"Successfully loaded and selected columns from {f}")
        except Exception as e:
            logging.warning(f"Could not read or process file {f}: {e}")

    if not df_list:
        logging.error("No dataframes were loaded.")
        return None

    df_full = pd.concat(df_list, ignore_index=True)
    logging.info(f"Merged data shape: {df_full.shape}")

    # --- Initial Cleaning ---
    # 1. Standardize Date
    df_full = standardize_date(df_full, 'Date')
    df_full = df_full.dropna(subset=['Date']) # Drop rows where date couldn't be parsed

    # 2. Standardize Team Names (Placeholder)
    df_full = standardize_team_names(df_full)

    # 3. Add Match ID
    df_full = add_match_id(df_full)

    # 4. Clean Numeric Columns (Targets, Stats, Odds)
    numeric_cols = TARGET_COLS + BASIC_STATS_COLS + ALL_ODDS_COLS
    df_full = clean_numeric_columns(df_full, numeric_cols)

    # 5. Drop duplicates if any based on MatchID
    df_full = df_full.drop_duplicates(subset=['MatchID'])

    # Sort by date for time-based operations
    df_full = df_full.sort_values(by='Date').reset_index(drop=True)

    logging.info(f"Data loaded and initially cleaned. Final shape: {df_full.shape}")
    logging.info(f"Date range: {df_full['Date'].min()} to {df_full['Date'].max()}")
    logging.info(f"Missing values summary:\n{df_full.isnull().sum()[df_full.isnull().sum() > 0]}")

    return df_full

if __name__ == '__main__':
    # Example usage:
    raw_data = load_and_merge_data(league_prefix=config.LEAGUE_TO_PROCESS)
    if raw_data is not None:
        print(raw_data.head())
        print(raw_data.info())