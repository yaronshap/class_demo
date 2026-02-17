"""
Simple Streamlit EDA app for the Iris dataset (scikit-learn).
- Shows first rows and summary statistics
- Lets the user select numeric columns
- Displays a histogram and a scatter plot

Run locally / in Codespaces:
    pip install -r requirements.txt
    streamlit run app.py --server.address 0.0.0.0 --server.port 8080
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets

# --- Data loading ----------------------------------------------------------
@st.cache_data
def load_iris_dataframe() -> pd.DataFrame:
    """Load the Iris dataset from scikit-learn and return a pandas DataFrame.
    Adds a human-readable `species` column for plotting.
    """
    iris = datasets.load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    # Add target (species) as a categorical column
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df


# --- App layout ------------------------------------------------------------
def main() -> None:
    st.title("Iris — Exploratory Data Analysis (Streamlit)")
    st.write("Load Iris from scikit-learn, inspect the data, and create interactive plots.")

    # Load data
    iris_df = load_iris_dataframe()

    # Data preview
    st.header("Data preview")
    st.dataframe(iris_df.head())

    # Summary statistics
    st.header("Summary statistics")
    st.dataframe(iris_df.describe())

    # Numeric column selection (user chooses which columns to analyze)
    numeric_columns = iris_df.select_dtypes(include="number").columns.tolist()
    selected_columns = st.multiselect(
        "Select numeric columns for plotting",
        options=numeric_columns,
        default=numeric_columns[:2],
        help="Pick one column for a histogram and two columns for a scatter plot",
    )

    if not selected_columns:
        st.warning("Please select at least one numeric column to see plots.")
        return

    # Histogram: show distribution of a selected numeric column
    st.subheader("Histogram")
    histogram_column = st.selectbox("Choose column for histogram", selected_columns, index=0)
    bins_count = st.slider("Number of bins", min_value=5, max_value=60, value=20)

    fig_hist, ax_hist = plt.subplots()
    ax_hist.hist(iris_df[histogram_column], bins=bins_count, color="#4C78A8", edgecolor="black")
    ax_hist.set_xlabel(histogram_column)
    ax_hist.set_ylabel("Count")
    ax_hist.set_title(f"Histogram: {histogram_column}")
    st.pyplot(fig_hist)

    # Scatter plot: requires at least two selected numeric columns
    st.subheader("Scatter plot")
    if len(selected_columns) < 2:
        st.info("Select at least two numeric columns (above) to display a scatter plot.")
    else:
        x_axis = st.selectbox("X axis", selected_columns, index=0)
        y_axis = st.selectbox("Y axis", selected_columns, index=1)

        fig_scatter, ax_scatter = plt.subplots()
        # Color points by species for easier visual separation
        for species_name, color in zip(iris_df["species"].cat.categories, ["#4C78A8", "#F58518", "#E45756"]):
            subset = iris_df[iris_df["species"] == species_name]
            ax_scatter.scatter(subset[x_axis], subset[y_axis], label=species_name, alpha=0.75, s=40, color=color)

        ax_scatter.set_xlabel(x_axis)
        ax_scatter.set_ylabel(y_axis)
        ax_scatter.set_title(f"Scatter: {x_axis} vs {y_axis}")
        ax_scatter.legend(title="species")
        st.pyplot(fig_scatter)

    # Footer / quick tips
    st.markdown("---")
    st.caption("Tip: run with `streamlit run app.py --server.address 0.0.0.0 --server.port 8080` in Codespaces.")


if __name__ == "__main__":
    main()
