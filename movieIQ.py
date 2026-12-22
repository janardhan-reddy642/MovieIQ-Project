
# ============================================================
# MovieIQ - Streamlit Movie Success Prediction Dashboard
# ============================================================

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

DATA_PATH = ROOT_DIR / "data" / "cleaned_movies.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"
FEATURE_PATH = ROOT_DIR / "models" / "feature_columns.pkl"
REPORT_PATH = ROOT_DIR / "reports" / "model_comparison.csv"

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="MovieIQ Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ------------------------------------------------------------
# CUSTOM STYLE
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }

    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }

    h1 {
        color: #1f4e79;
    }

    h2 {
        color: #2c3e50;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.title("🎬 MovieIQ")

st.subheader("Predictive Analytics on Film Success")

st.markdown(
    """
    Analyze movie performance and predict financial success
    using Machine Learning.

    **Project Objective:** Predict whether a movie is
    financially successful based on its features.
    """
)

st.divider()

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_features():
    return joblib.load(FEATURE_PATH)


if not DATA_PATH.exists():

    st.error(
        "Cleaned dataset not found! "
        "Please run the data preparation notebook first."
    )

    st.info(
        "Expected file: data/cleaned_movies.csv"
    )

    st.stop()


try:

    df = load_data()

except Exception as e:

    st.error(f"Dataset Loading Error: {e}")

    st.stop()


if df.empty:

    st.error("The movie dataset is empty.")

    st.stop()


# ------------------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------------------

st.sidebar.title("🎛️ Dashboard Controls")

st.sidebar.header("Movie Filters")

filtered_df = df.copy()

# Genre Filter

if "genres" in df.columns:

    genre_options = ["All"] + sorted(
        df["genres"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_genre = st.sidebar.selectbox(
        "Select Genre",
        genre_options
    )

    if selected_genre != "All":

        filtered_df = filtered_df[
            filtered_df["genres"].astype(str)
            == selected_genre
        ]


# Rating Filter

if "vote_average" in df.columns:

    ratings = pd.to_numeric(
        df["vote_average"],
        errors="coerce"
    )

    valid_ratings = ratings.dropna()

    if not valid_ratings.empty:

        rating_min = float(valid_ratings.min())
        rating_max = float(valid_ratings.max())

        min_rating = st.sidebar.slider(
            "Minimum Movie Rating",
            min_value=rating_min,
            max_value=rating_max,
            value=rating_min
        )

        filtered_df = filtered_df[
            pd.to_numeric(
                filtered_df["vote_average"],
                errors="coerce"
            ) >= min_rating
        ]


# ------------------------------------------------------------
# KPI METRICS
# ------------------------------------------------------------

st.header("📊 Movie Performance Overview")

col1, col2, col3, col4 = st.columns(4)

total_movies = len(filtered_df)

# Successful Movies

if "success" in filtered_df.columns:

    successful_movies = int(
        pd.to_numeric(
            filtered_df["success"],
            errors="coerce"
        ).fillna(0).sum()
    )

elif "success_label" in filtered_df.columns:

    successful_movies = int(
        (
            filtered_df["success_label"]
            .astype(str)
            .str.lower()
            .isin(["success", "successful", "1", "true"])
        ).sum()
    )

else:

    successful_movies = 0


# Success Rate

success_rate = (
    successful_movies / total_movies * 100
    if total_movies > 0
    else 0
)


# Average Rating

if "vote_average" in filtered_df.columns:

    average_rating = pd.to_numeric(
        filtered_df["vote_average"],
        errors="coerce"
    ).mean()

    if pd.isna(average_rating):
        average_rating = 0

else:

    average_rating = 0


# Display KPIs

col1.metric(
    "🎥 Total Movies",
    f"{total_movies:,}"
)

col2.metric(
    "✅ Successful Movies",
    f"{successful_movies:,}"
)

col3.metric(
    "📈 Success Rate",
    f"{success_rate:.2f}%"
)

col4.metric(
    "⭐ Average Rating",
    f"{average_rating:.2f}"
)


st.divider()

# ------------------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------

st.header("📈 Exploratory Data Analysis")

# ------------------------------------------------------------
# SUCCESS DISTRIBUTION
# ------------------------------------------------------------

if "success_label" in filtered_df.columns:

    st.subheader("Movie Success Distribution")

    success_counts = (
        filtered_df["success_label"]
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    success_counts.plot(
        kind="bar",
        color=["#3498db", "#e67e22"],
        ax=ax
    )

    ax.set_title("Movie Success Distribution")

    ax.set_xlabel("Success Category")

    ax.set_ylabel("Number of Movies")

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)

    st.pyplot(fig)

    plt.close(fig)

else:

    st.info(
        "success_label column not found in dataset."
    )


# ------------------------------------------------------------
# BUDGET VS REVENUE
# ------------------------------------------------------------

if (
    "budget" in filtered_df.columns
    and "revenue" in filtered_df.columns
):

    st.subheader("💰 Movie Budget vs Revenue")

    plot_df = filtered_df.copy()

    plot_df["budget"] = pd.to_numeric(
        plot_df["budget"],
        errors="coerce"
    )

    plot_df["revenue"] = pd.to_numeric(
        plot_df["revenue"],
        errors="coerce"
    )

    plot_df = plot_df.dropna(
        subset=["budget", "revenue"]
    )

    if not plot_df.empty:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.scatterplot(
            data=plot_df,
            x="budget",
            y="revenue",
            hue=(
                "success_label"
                if "success_label" in plot_df.columns
                else None
            ),
            ax=ax
        )

        ax.set_title("Budget vs Revenue")

        ax.set_xlabel("Movie Budget")

        ax.set_ylabel("Movie Revenue")

        ax.grid(alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info(
            "No valid budget and revenue values available."
        )


# ------------------------------------------------------------
# MOVIE RATING DISTRIBUTION
# ------------------------------------------------------------

if "vote_average" in filtered_df.columns:

    st.subheader("⭐ Movie Rating Distribution")

    rating_data = pd.to_numeric(
        filtered_df["vote_average"],
        errors="coerce"
    ).dropna()

    if not rating_data.empty:

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.histplot(
            rating_data,
            bins=20,
            kde=True,
            color="#3498db",
            ax=ax
        )

        ax.set_title("Movie Ratings")

        ax.set_xlabel("Rating")

        ax.set_ylabel("Number of Movies")

        st.pyplot(fig)

        plt.close(fig)


st.divider()

# ------------------------------------------------------------
# MOVIE DATA TABLE
# ------------------------------------------------------------

st.header("🎥 Movie Dataset")

st.write(
    "Explore the movie dataset based on your selected filters."
)

st.dataframe(
    filtered_df,
    width="stretch"
)

# ------------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------------

st.header("🤖 Machine Learning Model Performance")

if REPORT_PATH.exists():

    try:

        results = pd.read_csv(REPORT_PATH)

        st.subheader("Model Comparison Results")

        st.dataframe(
            results,
            width="stretch"
        )

        metric_columns = [
            col
            for col in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]
            if col in results.columns
        ]

        if (
            metric_columns
            and "Model" in results.columns
        ):

            st.subheader("📊 Model Performance Comparison")

            chart_data = results.set_index(
                "Model"
            )[metric_columns]

            st.bar_chart(
                chart_data,
                width="stretch"
            )

    except Exception as e:

        st.error(
            f"Model Report Loading Error: {e}"
        )

else:

    st.warning(
        "Model comparison report not found."
    )

    st.info(
        "Run the model training notebook to generate "
        "reports/model_comparison.csv"
    )


st.divider()

# ------------------------------------------------------------
# MOVIE SUCCESS PREDICTION
# ------------------------------------------------------------

st.header("🔮 Predict Movie Financial Success")

st.write(
    """
    Enter movie information below.

    The trained Machine Learning model will estimate
    whether the movie is financially successful.
    """
)

if (
    MODEL_PATH.exists()
    and FEATURE_PATH.exists()
):

    try:

        model = load_model()

        feature_columns = load_features()

        input_data = {}

        st.subheader("Movie Input Features")

        # Create user input fields

        for feature in feature_columns:

            if feature in df.columns:

                # Numeric Features

                if pd.api.types.is_numeric_dtype(
                    df[feature]
                ):

                    median_value = pd.to_numeric(
                        df[feature],
                        errors="coerce"
                    ).median()

                    if pd.isna(median_value):

                        median_value = 0.0

                    input_data[feature] = st.number_input(
                        feature.replace(
                            "_", " "
                        ).title(),

                        value=float(median_value)
                    )

                # Categorical Features

                else:

                    options = (
                        df[feature]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if options:

                        input_data[feature] = st.selectbox(
                            feature.replace(
                                "_", " "
                            ).title(),

                            options
                        )

                    else:

                        input_data[feature] = "Unknown"

            else:

                input_data[feature] = 0


        st.divider()

        # ----------------------------------------------------
        # PREDICTION BUTTON
        # ----------------------------------------------------

        if st.button(
            "🔮 Predict Movie Success",
            width="stretch"
        ):

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            try:

                threshold = 0.70

                probability = None

                # Probability Prediction

                if hasattr(
                    model,
                    "predict_proba"
                ):

                    probabilities = model.predict_proba(
                        input_df
                    )[0]

                    classes = list(
                        model.classes_
                    )

                    if 1 in classes:

                        success_index = classes.index(1)

                        probability = probabilities[
                            success_index
                        ]

                    else:

                        st.error(
                            "Success class 1 not found "
                            "in trained model classes."
                        )

                        st.stop()


                    # Threshold Decision

                    if probability >= threshold:

                        prediction = 1

                    else:

                        prediction = 0

                else:

                    prediction = model.predict(
                        input_df
                    )[0]


                # ------------------------------------------------
                # DISPLAY PREDICTION RESULT
                # ------------------------------------------------

                st.subheader(
                    "Prediction Result"
                )

                if prediction == 1:

                    st.success(
                        "🎉 Prediction: Financially Successful Movie"
                    )

                else:

                    st.warning(
                        "Prediction: Financially Unsuccessful Movie"
                    )


                # ------------------------------------------------
                # DISPLAY PROBABILITY
                # ------------------------------------------------

                if probability is not None:

                    st.metric(
                        "Estimated Success Probability",
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        float(probability)
                    )

                    st.caption(
                        f"Decision Threshold: {threshold * 100:.0f}%"
                    )

                    st.info(
                        "A probability at or above 70% "
                        "is classified as successful."
                    )


            except Exception as e:

                st.error(
                    f"Prediction Error: {e}"
                )

    except Exception as e:

        st.error(
            f"Model Loading Error: {e}"
        )

else:

    st.warning(
        "Trained model files are missing."
    )

    st.info(
        "Run MovieIQ_Analysis.ipynb first to generate "
        "best_model.pkl and feature_columns.pkl."
    )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "MovieIQ | Machine Learning | "
    "Film Success Analytics | Streamlit Dashboard"
)

st.caption(
    "Developed for Predictive Analytics on Film Success."
)
