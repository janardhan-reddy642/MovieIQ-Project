
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "cleaned_movies.csv"

ASSETS_DIR = ROOT_DIR / "assets"

ASSETS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD CLEANED DATA
# ==========================================

def load_data():

    print("\nLoading Cleaned Movie Dataset...")

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}\n"
            "Run Stage 1 first:\n"
            "python src/data_preparation.py"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset Loaded Successfully!")

    print("Dataset Shape:", df.shape)

    return df


# ==========================================
# 3. BUDGET VS REVENUE ANALYSIS
# ==========================================

def budget_revenue_analysis(df):

    print("\n========== BUDGET VS REVENUE ==========")

    correlation = df["budget"].corr(
        df["revenue"]
    )

    print(
        f"Budget-Revenue Correlation: {correlation:.3f}"
    )

    if correlation > 0:

        print(
            "Interpretation: Budget and revenue "
            "have a positive linear association."
        )

    else:

        print(
            "Interpretation: Budget and revenue "
            "do not show a positive linear association."
        )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="budget",
        y="revenue",
        hue="success",
        alpha=0.7,
        ax=ax
    )

    ax.set_title(
        "Movie Budget vs Revenue"
    )

    ax.set_xlabel(
        "Movie Budget"
    )

    ax.set_ylabel(
        "Movie Revenue"
    )

    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "budget_revenue.png",
        dpi=300
    )

    plt.close(fig)

    print(
        "Chart Saved: assets/budget_revenue.png"
    )


# ==========================================
# 4. GENRE ANALYSIS
# ==========================================

def genre_analysis(df):

    print("\n========== GENRE ANALYSIS ==========")

    genre_df = df.copy()

    # Split multiple genres
    genre_df["genres"] = (
        genre_df["genres"]
        .fillna("")
        .str.split(",")
    )

    # One row per movie-genre combination
    genre_df = genre_df.explode("genres")

    genre_df["genres"] = (
        genre_df["genres"]
        .str.strip()
    )

    # Remove empty genres
    genre_df = genre_df[
        genre_df["genres"] != ""
    ].copy()

    # Genre counts
    genre_counts = (
        genre_df["genres"]
        .value_counts()
    )

    print("\nTop 10 Most Common Genres:")

    print(
        genre_counts.head(10)
    )

    # ==========================================
    # MOST COMMON GENRES CHART
    # ==========================================

    fig, ax = plt.subplots(figsize=(10, 6))

    genre_counts.head(10).sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_title(
        "Top 10 Most Common Movie Genres"
    )

    ax.set_xlabel(
        "Number of Movies"
    )

    ax.set_ylabel(
        "Genre"
    )

    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "top_genres.png",
        dpi=300
    )

    plt.close(fig)

    # ==========================================
    # GENRE SUCCESS RATE
    # ==========================================

    genre_stats = (
        genre_df.groupby("genres")
        .agg(
            total_movies=("success", "count"),
            success_rate=("success", "mean")
        )
    )

    genre_stats["success_rate"] = (
        genre_stats["success_rate"] * 100
    )

    # Require at least 10 movies for comparison
    genre_stats = genre_stats[
        genre_stats["total_movies"] >= 10
    ]

    genre_stats = genre_stats.sort_values(
        "success_rate",
        ascending=False
    )

    print("\nGenre Success Rates")
    print("(Genres with at least 10 movies):")

    print(
        genre_stats.round(2)
    )

    print("\nTop 10 Genres by Success Rate:")

    print(
        genre_stats.head(10).round(2)
    )

    # ==========================================
    # GENRE SUCCESS RATE CHART
    # ==========================================

    top_genres = genre_stats.head(10)

    fig, ax = plt.subplots(figsize=(10, 6))

    top_genres["success_rate"].sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_title(
        "Top 10 Genres by Financial Success Rate"
    )

    ax.set_xlabel(
        "Success Rate (%)"
    )

    ax.set_ylabel(
        "Genre"
    )

    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "genre_success.png",
        dpi=300
    )

    plt.close(fig)

    print(
        "Genre Charts Saved Successfully!"
    )


# ==========================================
# 5. SUCCESS FEATURE ANALYSIS
# ==========================================

def success_feature_analysis(df):

    print("\n========== SUCCESS FEATURE ANALYSIS ==========")

    features = [
        "popularity",
        "runtime",
        "vote_average"
    ]

    # Group statistics
    grouped_stats = (
        df.groupby("success")[features]
        .agg(["mean", "median"])
    )

    print("\nFeature Statistics by Success Class:")

    print(
        grouped_stats.round(2)
    )

    # ==========================================
    # BOX PLOTS
    # ==========================================

    for feature in features:

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.boxplot(
            data=df,
            x="success",
            y=feature,
            hue="success",
            legend=False,
            ax=ax
        )

        ax.set_title(
            f"{feature.title()} vs Movie Success"
        )

        ax.set_xlabel(
            "Success (0 = No, 1 = Yes)"
        )

        ax.set_ylabel(
            feature.title()
        )

        plt.tight_layout()

        plt.savefig(
            ASSETS_DIR / f"{feature}_success.png",
            dpi=300
        )

        plt.close(fig)

        print(
            f"Chart Saved: assets/{feature}_success.png"
        )


# ==========================================
# 6. CORRELATION HEATMAP
# ==========================================

def correlation_analysis(df):

    print("\n========== CORRELATION ANALYSIS ==========")

    numeric_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "success"
    ]

    correlation_matrix = (
        df[numeric_columns].corr()
    )

    print("\nCorrelation Matrix:")

    print(
        correlation_matrix.round(2)
    )

    # ==========================================
    # HEATMAP
    # ==========================================

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        "MovieIQ Numeric Feature Correlation Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close(fig)

    print(
        "Chart Saved: assets/correlation_heatmap.png"
    )

    # ==========================================
    # STRONG CORRELATIONS
    # ==========================================

    print("\nStrong Feature Correlations:")

    for i in range(len(numeric_columns)):

        for j in range(i + 1, len(numeric_columns)):

            feature1 = numeric_columns[i]

            feature2 = numeric_columns[j]

            corr_value = correlation_matrix.loc[
                feature1, feature2
            ]

            if abs(corr_value) >= 0.70:

                print(
                    f"{feature1} and {feature2}: "
                    f"{corr_value:.2f}"
                )


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    df = load_data()

    required_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "title",
        "genres",
        "success"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    budget_revenue_analysis(df)

    genre_analysis(df)

    success_feature_analysis(df)

    correlation_analysis(df)

    print("\n====================================")

    print(
        "STAGE 2 EXPLORATORY DATA ANALYSIS COMPLETED"
    )

    print(
        "All charts saved inside assets folder."
    )

    print(
        "===================================="
    )


# ==========================================
# 8. EXECUTION
# ==========================================

if __name__ == "__main__":

    main()
