
from pathlib import Path
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "movies.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

def run_statistical_tests():

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["budget", "revenue"])

    df = df[(df["budget"] > 0) & (df["revenue"] > 0)]

    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    successful = df[df["success"] == 1]["revenue"]
    unsuccessful = df[df["success"] == 0]["revenue"]

    print("\nMovieIQ Statistical Analysis")
    print("=" * 40)

    print("Total Movies:", len(df))
    print("Successful Movies:", len(successful))
    print("Unsuccessful Movies:", len(unsuccessful))

    if len(successful) < 2 or len(unsuccessful) < 2:
        print("Not enough data for statistical testing.")
        return

    # Independent T-Test
    t_stat, p_value = ttest_ind(
        successful,
        unsuccessful,
        equal_var=False
    )

    print("\nIndependent T-Test")
    print("T Statistic:", t_stat)
    print("P Value:", p_value)

    if p_value < 0.05:
        print("Result: Statistically Significant")
    else:
        print("Result: Not Statistically Significant")

    # Mann-Whitney U Test
    u_stat, mw_p_value = mannwhitneyu(
        successful,
        unsuccessful,
        alternative="two-sided"
    )

    print("\nMann-Whitney U Test")
    print("U Statistic:", u_stat)
    print("P Value:", mw_p_value)

    results = pd.DataFrame({
        "Test": ["Independent T-Test", "Mann-Whitney U"],
        "Statistic": [t_stat, u_stat],
        "P_Value": [p_value, mw_p_value]
    })

    results.to_csv(
        REPORT_DIR / "statistical_test_results.csv",
        index=False
    )

    print("\nResults saved successfully!")

if __name__ == "__main__":
    run_statistical_tests()
