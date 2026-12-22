
import pandas as pd
import ast
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "movies.csv"

OUTPUT_PATH = ROOT_DIR / "data" / "cleaned_movies.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\nLoading Movie Dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found: {DATA_PATH}\n"
            "Please place movies.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset Loaded Successfully!")

    return df


# ==========================================
# 3. INSPECT DATA
# ==========================================

def inspect_data(df):

    print("\n========== ORIGINAL DATA ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Columns:")
    print(df.columns.tolist())

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nSummary Statistics:")
    print(df.describe())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nZero Budget Rows:")
    print((df["budget"] == 0).sum())

    print("\nZero Revenue Rows:")
    print((df["revenue"] == 0).sum())


# ==========================================
# 4. CLEAN DATA
# ==========================================

def clean_data(df):

    print("\n========== DATA CLEANING ==========")

    original_rows = len(df)

    # Remove duplicate rows
    df = df.drop_duplicates().copy()

    print("Duplicates Removed:",
          original_rows - len(df))

    # Required columns
    required_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "title",
        "genres"
    ]

    # Check required columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert numeric columns
    numeric_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove missing required values
    before_missing = len(df)

    df = df.dropna(
        subset=required_columns
    ).copy()

    print("Missing/Invalid Rows Removed:",
          before_missing - len(df))

    # Remove invalid financial records
    before_zero = len(df)

    df = df[
        (df["budget"] > 0) &
        (df["revenue"] > 0)
    ].copy()

    print("Zero/Negative Budget or Revenue Rows Removed:",
          before_zero - len(df))

    # ==========================================
    # 5. CREATE SUCCESS TARGET
    # ==========================================

    df["success"] = (
        df["revenue"] > df["budget"]
    ).astype(int)

    print("\nSuccess Target Created!")

    # ==========================================
    # 6. CLEAN GENRES
    # ==========================================

    def extract_genres(value):

        try:

            genre_list = ast.literal_eval(value)

            if isinstance(genre_list, list):

                genre_names = [
                    item["name"]
                    for item in genre_list
                    if isinstance(item, dict)
                    and "name" in item
                ]

                return ", ".join(genre_names)

        except (ValueError, SyntaxError, TypeError):

            pass

        return str(value)

    df["genres"] = df["genres"].apply(
        extract_genres
    )

    print("Genres Cleaned Successfully!")

    return df


# ==========================================
# 7. SAVE CLEANED DATA
# ==========================================

def save_data(df):

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCleaned Dataset Saved Successfully!")

    print("Output File:", OUTPUT_PATH)


# ==========================================
# 8. FINAL REPORT
# ==========================================

def final_report(df):

    print("\n========== FINAL DATA REPORT ==========")

    print("\nCleaned Dataset Shape:")
    print(df.shape)

    print("\nFinal Missing Values:")
    print(df.isnull().sum())

    print("\nSuccess Distribution:")
    print(df["success"].value_counts())

    print("\nSuccess Percentage:")
    print(
        df["success"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nSuccessful Movies:",
          (df["success"] == 1).sum())

    print("\nUnsuccessful Movies:",
          (df["success"] == 0).sum())


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    df = load_data()

    inspect_data(df)

    cleaned_df = clean_data(df)

    final_report(cleaned_df)

    save_data(cleaned_df)

    print("\n===================================")
    print("STAGE 1 DATA PREPARATION COMPLETED")
    print("===================================")


# ==========================================
# 10. EXECUTION
# ==========================================

if __name__ == "__main__":

    main()
