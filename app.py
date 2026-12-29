
import streamlit as st
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats import ttest_ind
from scipy.stats import pearsonr
import numpy as np
from google.genai import errors
import os
from dotenv import load_dotenv
from google import genai
import json
from google.genai import types
import re


st.set_page_config(page_title="AI Data Analyst", layout="wide")

# The data dashboard works even when the Gemini key has not been configured.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
DATA_LIMIT = 100_000           # Upper bound for expensive exploratory statistics
PROFILE_LIMIT = 50_000        # Sampling avoids repeated expensive nunique / duplicate checks
SCATTER_LIMIT = 3_000         # Browser charts never receive the full large dataset


def require_ai():
    if client is None:
        st.warning("AI features require GEMINI_API_KEY in your local .env file.")
        return False
    return True


def capped_sample(frame, limit=DATA_LIMIT):
    """Deterministic sample; original rows are never modified."""
    if len(frame) > limit:
        return frame.sample(n=limit, random_state=42)
    return frame


def safe_unique_count(series):
    return int(series.nunique(dropna=True))


if "business_ai_answer" not in st.session_state:
    st.session_state["business_ai_answer"] = None


if "statistical_ai_answer" not in st.session_state:
    st.session_state["statistical_ai_answer"] = None


if "ask_data_answer" not in st.session_state:
    st.session_state["ask_data_answer"] = None


if "correlation_result" not in st.session_state:
    st.session_state["correlation_result"] = None


if "previous_dataset_id" not in st.session_state:
    st.session_state["previous_dataset_id"] = None
if "chi_square_result" not in st.session_state:
    st.session_state["chi_square_result"] = None
if "ttest_result" not in st.session_state:
    st.session_state["ttest_result"] = None

st.title("AI Data Analyst")
st.markdown(
    """
    **AI-Powered Business Intelligence & Statistical Analytics**

    Upload your CSV or Excel dataset to explore data,
    perform statistical tests, visualize trends,
    and generate AI-powered business insights.
    """
)

st.divider()

st.markdown("""
<style>
/* KPI card styling */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172B4D, #213B63);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #345B93;
}

div[data-testid="stMetricLabel"] {
    color: #B8D4FF;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

/* Button styling */
.stButton > button {
    border-radius: 10px;
    border: 1px solid #38BDF8;
}

/* Tab styling */
button[data-baseweb="tab"][aria-selected="true"] {
    color: #38BDF8;
}
</style>
""", unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.title("AI Data Analyst")

    st.markdown("### Project Features")
    st.write("Data Profiling")
    st.write("Data Visualization")
    st.write("Statistical Analysis")
    st.write("AI Business Assistant")

    st.divider()

    st.caption("Powered by Python, Streamlit & Gemini AI")


# Dataset Upload
uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)


def calculate_group_analysis(df, category_col, numeric_col, operation="mean"):

    # Validate selected columns
    if category_col not in df.columns or numeric_col not in df.columns:
        raise ValueError("Selected columns not found in dataset.")

    if not pd.api.types.is_numeric_dtype(df[numeric_col]):
        raise ValueError("Selected numeric column contains non-numeric data.")

    # Do not construct enormous result tables from near-unique group labels.
    if df[category_col].nunique(dropna=True) > 5000:
        raise ValueError(
            "Selected grouping column has over 5,000 categories. "
            "Choose a lower-cardinality category to keep the app responsive."
        )

    # Perform group-wise calculation
    if operation == "mean":
        result = df.groupby(category_col)[numeric_col].mean()

    elif operation == "sum":
        result = df.groupby(category_col)[numeric_col].sum()

    elif operation == "count":
        result = df.groupby(category_col)[numeric_col].count()

    else:
        raise ValueError("Unsupported operation.")

    return result.sort_values(ascending=False)

def safe_group_analysis(df, category_col, numeric_col,
                        operation="mean", max_groups=50):

    if category_col not in df.columns or numeric_col not in df.columns:
        raise ValueError("Selected column not found.")

    if operation not in ["mean", "sum", "count"]:
        raise ValueError("Unsupported operation.")

    if not pd.api.types.is_numeric_dtype(df[numeric_col]):
        raise ValueError("Numeric column required.")

    result = (
        df.groupby(category_col, dropna=False, observed=True)
        [numeric_col]
        .agg(operation)
        .reset_index(name="Result")
    )

    total_groups = len(result)

    result = result.nlargest(
        min(max_groups, total_groups),
        "Result"
    )

    return result, total_groups

def identify_id_columns(df):
    id_columns = []

    for col in df.columns:
        column_name = col.lower().strip()

        if (
            column_name == "id"
            or column_name.endswith("_id")
            or column_name.replace(" ", "_").endswith(("_identifier", "_reference"))
            or column_name in ("reference", "record_number", "case_number")
            or column_name in ("index", "row_number")
        ):
            id_columns.append(col)

    return id_columns


def interpret_user_question(client, question, df):

    # Get dataset columns
    columns = df.columns.tolist()

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()


    # Detect identifiers
    id_columns = identify_id_columns(df)

    # Exclude ID columns from numerical analysis
    numeric_cols = [
        col for col in numeric_cols
        if col not in id_columns
    ]


    prompt = f"""
    You are a data analysis query interpreter.

    User Question:
    {question}

    Available Columns:
    {columns}

    Numerical Columns:
    {numeric_cols}

    Identify the correct columns and aggregation.

    Return ONLY valid JSON in this format:

    {{
        "category_col": "column_name",
        "numeric_col": "column_name",
        "operation": "mean"
    }}


    Identifier Columns:
    {id_columns}

    Rules for Identifiers:
    - Never select identifier columns as numerical metrics.
    - Identifier columns can be used for grouping only
      when explicitly requested and meaningful.


    Allowed operations: mean, sum, count.

    Rules:
    - Use exact column names from the dataset.
    - Never invent columns.
    - The numeric column must be numerical.
    - If the question cannot be answered using
      these operations, return null values.
    - Do not include explanations or Markdown.
    """

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json"
    ),
)

    query_details = json.loads(response.text)

    category_col = query_details.get("category_col")
    numeric_col = query_details.get("numeric_col")
    operation = query_details.get("operation")

    # Validate Gemini output
    if (
        category_col not in columns
        or numeric_col not in numeric_cols
        or operation not in ["mean", "sum", "count"]
    ):
        raise ValueError(
            "The question cannot be mapped to a supported calculation."
        )

    return query_details


if uploaded_file is not None:


    import hashlib

    dataset_id = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

  
    if st.session_state["previous_dataset_id"] != dataset_id:
        st.session_state["business_ai_answer"] = None
        st.session_state["statistical_ai_answer"] = None
        st.session_state["ask_data_answer"] = None
        st.session_state["correlation_result"] = None
        st.session_state["chi_square_result"] = None
        st.session_state["ttest_result"] = None
        st.session_state["previous_dataset_id"] = dataset_id



    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(
                uploaded_file,
                sep=None,
                engine="python"
        )
        else:
            df = pd.read_excel(uploaded_file)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        st.error(f"Could not read the dataset: {exc}")
        st.stop()

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded dataset has no usable rows or columns.")
        st.stop()

    # Safe currency column conversion
    df = df.copy()

    for col in df.columns:
        name = col.lower().strip()

        if any(word in name for word in [
            "cost", "price", "amount", "revenue", "spend"
        ]) and (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):
            original = df[col]

            cleaned = (
                original.astype("string")
                .str.replace(r"[₹$,]", "", regex=True)
                .str.strip()
            )

            converted = pd.to_numeric(
                cleaned,
                errors="coerce"
            )

            invalid_count = (
                original.notna() & converted.isna()
            ).sum()

            if invalid_count == 0:
                df[col] = converted

    # Work with a representative sample for expensive profiling operations.
    # All business aggregations still use the entire uploaded dataset.
    profile_df = capped_sample(df, PROFILE_LIMIT)
    if len(profile_df) < len(df):
        st.info(
            f"Large dataset ({len(df):,} rows). Quality and unique-count "
            f"profiling uses a {len(profile_df):,}-row sample for responsiveness. "
            "Sampled duplicate counts are not full-dataset duplicate totals."
        )



    
    # Uploaded Dataset Information
    with st.sidebar:
        st.divider()
        st.subheader("Current Dataset")

        st.write("File:", uploaded_file.name)
        st.metric("Total Rows", df.shape[0])
        st.metric("Total Columns", df.shape[1])


    st.success("Dataset uploaded successfully!")


    tab1, tab2, tab3, tab4 = st.tabs([
        "Data Overview",
        "Visualizations",
        "Statistical Analysis",
        "AI Business Assistant"
    ])


    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.write("Total Rows:", df.shape[0])
        st.write("Total Columns:", df.shape[1])

        # Automatic Data Profiling
        st.subheader("Data Quality Report")

        missing_values = df.isnull().sum().sum()
        duplicate_rows = int(profile_df.duplicated().sum())
        duplicate_is_sampled = len(profile_df) < len(df)

        numerical_cols = df.select_dtypes(
            include="number"
        ).columns

        categorical_cols = df.select_dtypes(
            exclude="number"
        ).columns

        # below we create kpi card in data overview
        
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            with st.container(border=True):
                st.metric("Missing Values", missing_values)

        with col2:
            with st.container(border=True):
                st.metric(
                    "Duplicate Rows (sample)" if duplicate_is_sampled else "Duplicate Rows",
                    duplicate_rows
                )

        with col3:
            with st.container(border=True):
                st.metric("Numerical Columns", len(numerical_cols))

        with col4:
            with st.container(border=True):
                st.metric("Categorical Columns", len(categorical_cols))


        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values" + (" (sample)" if duplicate_is_sampled else ""):
                profile_df.nunique().values,
            "Duplicate Values": [
            df[col].duplicated().sum()
            for col in df.columns]
            })

        st.dataframe(column_info)

        # Download Data Quality Report
        report_csv = column_info.to_csv(index=False)

        st.download_button(
            label="Download Data Quality Report",
            data=report_csv,
            file_name="data_quality_report.csv",
            mime="text/csv"
        )

        # Dynamic Data Type Validation
        st.subheader("Data Type Validation")

        type_issues = []

        for col in df.columns:
            series = df[col]

            if not (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
            ):
                continue

            sample = (
                series.dropna()
                .astype("string")
                .str.strip()
            )

            sample = sample[sample.ne("")].head(1000)

            if sample.empty:
                continue

            cleaned = sample.str.replace(
                r"[₹$€,]", "", regex=True
            )

            numeric_rate = pd.to_numeric(
                cleaned, errors="coerce"
            ).notna().mean()

            name = str(col).lower().strip()

            if any(x in name for x in [
                "id", "code", "phone", "mobile", "pin", "zip"
            ]):
                continue

            if numeric_rate >= 0.90:
                suggested = "Numeric"
                confidence = numeric_rate

            else:
                date_like = sample.str.contains(
                    r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}",
                    regex=True,
                    na=False
                )

                date_rate = 0.0

                if date_like.mean() >= 0.80:
                    converted_dates = pd.to_datetime(
                        sample,
                        format="mixed",
                        errors="coerce"
                    )
                    date_rate = converted_dates.notna().mean()

                if date_rate >= 0.90:
                    suggested = "Datetime"
                    confidence = date_rate
                else:
                    continue

            type_issues.append({
                "Column": col,
                "Current Type": str(series.dtype),
                "Suggested Type": suggested,
                "Confidence (%)": round(confidence * 100, 2)
            })

        if type_issues:
            st.warning("Potential data type issues detected.")
            st.dataframe(
                pd.DataFrame(type_issues),
                hide_index=True
            )
        else:
            st.success("No obvious data type issues detected.")

        # Numeric Conversion Validation
        numeric_candidates = [
            issue["Column"]
            for issue in type_issues
            if issue["Suggested Type"] == "Numeric"
        ]

        if numeric_candidates:
            st.subheader("Numeric Conversion Check")

            selected_col = st.selectbox(
                "Select Column to Validate",
                numeric_candidates
            )

            cleaned_values = (
                df[selected_col]
                .astype("string")
                .str.replace(r"[₹$€,]", "", regex=True)
                .str.strip()
            )

            converted = pd.to_numeric(
                cleaned_values,
                errors="coerce"
            )

            invalid_count = (
                df[selected_col].notna()
                & converted.isna()
            ).sum()

            st.write("Invalid Numeric Values:", invalid_count)

            st.dataframe(pd.DataFrame({
                "Original": df[selected_col].head(10),
                "Converted": converted.head(10)
            }))

            if invalid_count == 0:
                st.success("Numeric conversion is valid.")
            else:
                st.warning("Some values cannot be converted.")


        # Date Validation
        st.subheader("Date Validation")

        date_candidates = list(dict.fromkeys(
            [
                issue["Column"]
                for issue in type_issues
                if issue["Suggested Type"] == "Datetime"
            ] + [
                col for col in df.columns
                if pd.api.types.is_datetime64_any_dtype(df[col])
            ]
        ))

        if date_candidates:
            date_col = st.selectbox(
                "Select Date Column",
                date_candidates
            )

            converted_dates = pd.to_datetime(
                df[date_col],
                errors="coerce"
            )

            invalid_dates = (
                df[date_col].notna()
                & converted_dates.isna()
            ).sum()

            st.write("Invalid Date Values:", invalid_dates)

            st.dataframe(pd.DataFrame({
                "Original": df[date_col].head(10),
                "Converted": converted_dates.head(10)
            }))

            if invalid_dates == 0:
                st.success("Date column can be converted.")
            else:
                st.warning("Some date values are invalid.")
        else:
            st.info("No date columns detected.")



    with tab2:

        # Automatic Data Visualization
        st.subheader("Data Visualization")

        if len(numerical_cols) > 0:

            selected_col = st.selectbox(
                "Select a Numerical Column",
                numerical_cols
            )

            # Create histogram data
            values = df[selected_col].dropna()

            if not values.empty:
                values = capped_sample(values)
                if len(values) < df[selected_col].notna().sum():
                    st.caption("Histogram uses up to 100,000 sampled observations.")
                bins = pd.cut(values, bins=20)

                chart_data = bins.value_counts().sort_index()

                chart_data.index = chart_data.index.astype(str)

                st.bar_chart(chart_data)
            else:
                st.warning("No valid values available.")


        # Categorical Data Visualization
        st.subheader("Categorical Data Visualization")

        # Include text, boolean and numeric category codes
        category_options = df.select_dtypes(
            exclude="number"
        ).columns.tolist()

        profile_integer = profile_df.select_dtypes(include="integer")
        category_options += profile_integer.columns[
            profile_integer.nunique(dropna=True) <= 20
        ].tolist()
        category_options = list(dict.fromkeys(category_options))

        if category_options:

            selected_category = st.selectbox(
                "Select a Categorical Column",
                category_options
            )

            category_counts = (
                profile_df[selected_category]
                .value_counts()
                .head(20)
            )
            if len(profile_df) < len(df):
                st.caption("Category chart shows the top categories in a 50,000-row sample.")

            category_counts.index = category_counts.index.astype(str)

            st.bar_chart(category_counts)

    with tab3:
        st.subheader("Chi-Square Test")
        id_columns = identify_id_columns(df)
        unique_in_sample = profile_df.nunique(dropna=True)
        chi_category_options = [
            col for col in df.columns
            if col not in id_columns and 2 <= unique_in_sample[col] <= 20
        ]

        if len(chi_category_options) >= 2:
            col_a = st.selectbox("Select First Categorical Column", chi_category_options, key="chi_a")
            col_b = st.selectbox(
                "Select Second Categorical Column",
                [col for col in chi_category_options if col != col_a],
                key="chi_b"
            )
            previous_chi = st.session_state["chi_square_result"]
            if previous_chi and previous_chi["columns"] != (col_a, col_b):
                st.session_state["chi_square_result"] = None
            if st.button("Run Chi-Square Test", key="run_chi_square"):
                st.session_state["chi_square_result"] = None
                complete_chi = df[[col_a, col_b]].dropna()
                chi_data = capped_sample(complete_chi)
                # Guard against high-cardinality choices suggested by a sample.
                if len(chi_data) < len(complete_chi):
                    st.caption("Chi-Square uses up to 100,000 randomly sampled complete rows.")
                if any(chi_data[c].nunique() > 20 for c in (col_a, col_b)):
                    st.warning("Select two columns with at most 20 categories each.")
                else:
                    contingency_table = pd.crosstab(chi_data[col_a], chi_data[col_b])
                    st.dataframe(contingency_table)
                    if min(contingency_table.shape) >= 2:
                        try:
                            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
                            n_obs = int(contingency_table.to_numpy().sum())
                            r_count, c_count = contingency_table.shape
                            cramers_v = float(np.sqrt(chi2 / (n_obs * min(r_count - 1, c_count - 1))))
                            result = {
                                "columns": (col_a, col_b), "chi2": float(chi2),
                                "p_value": float(p_value), "cramers_v": cramers_v,
                                "sample_size": n_obs, "low_expected": bool((expected < 5).any()),
                            }
                            st.session_state["chi_square_result"] = result
                            st.write("Chi-Square Statistic:", round(chi2, 4))
                            st.write("P-Value:", f"{p_value:.3e}")
                            st.write("Cramér's V (association strength, 0–1):", round(cramers_v, 4))
                            if (expected < 5).any():
                                st.warning("Some expected counts are below 5. Interpret p-values cautiously.")
                            if p_value < 0.05:
                                st.success("Statistically significant association (p < 0.05)")
                            else:
                                st.info("No statistically significant association at 0.05")
                        except ValueError as exc:
                            st.warning(f"Chi-Square could not be computed: {exc}")
                    else:
                        st.warning("Both selected columns require at least two categories.")
        else:
            st.info("Chi-Square needs two non-ID columns containing 2–20 categories.")

        st.subheader("Independent T-Test (Welch's)")
        ttest_numeric_options = [c for c in numerical_cols if c not in id_columns]
        binary_cols = [
            col for col in category_options
            if col not in id_columns and unique_in_sample[col] == 2
        ]
        if ttest_numeric_options and binary_cols:
            numeric_col = st.selectbox("Select Numerical Column", ttest_numeric_options, key="ttest_num")
            group_col = st.selectbox("Select Group Column", binary_cols, key="ttest_group")
            previous_ttest = st.session_state["ttest_result"]
            if previous_ttest and previous_ttest["columns"] != (numeric_col, group_col):
                st.session_state["ttest_result"] = None
            if st.button("Run T-Test", key="run_ttest"):
                st.session_state["ttest_result"] = None
                clean_data = capped_sample(df[[numeric_col, group_col]].dropna())
                groups = clean_data[group_col].unique()
                if len(groups) != 2:
                    st.warning("Choose a column containing exactly two groups.")
                else:
                    group1 = clean_data.loc[clean_data[group_col] == groups[0], numeric_col]
                    group2 = clean_data.loc[clean_data[group_col] == groups[1], numeric_col]
                    if len(group1) < 2 or len(group2) < 2 or group1.nunique() < 2 and group2.nunique() < 2:
                        st.warning("Each group needs two values and some variation to run a useful T-test.")
                    else:
                        t_stat, p_val = ttest_ind(group1, group2, equal_var=False, nan_policy="omit")
                        if not (np.isfinite(t_stat) and np.isfinite(p_val)):
                            st.warning("The selected groups do not support a valid T-test.")
                        else:
                            st.session_state["ttest_result"] = {
                                "columns": (numeric_col, group_col),
                                "group1": str(groups[0]), "group2": str(groups[1]),
                                "mean1": float(group1.mean()), "mean2": float(group2.mean()),
                                "t": float(t_stat), "p_value": float(p_val),
                                "sample_size": len(clean_data),
                            }
                            st.write(f"{group_col} = {groups[0]} Mean:", round(group1.mean(), 2))
                            st.write(f"{group_col} = {groups[1]} Mean:", round(group2.mean(), 2))
                            st.write("T-Statistic:", round(float(t_stat), 4))
                            st.write("P-Value:", f"{p_val:.3e}")
                            if len(clean_data) < len(df):
                                st.caption("T-test uses a reproducible random sample of up to 100,000 complete rows.")
                            if p_val < 0.05:
                                st.success("Significant difference between group means (p < 0.05)")
                            else:
                                st.info("No significant difference at 0.05")
        else:
            st.info("T-test requires a non-ID numerical column and a two-category group column.")

        st.subheader("Correlation Analysis")
        continuous_cols = [
            col for col in numerical_cols
            if col not in id_columns and unique_in_sample[col] > 20
        ]
        if len(continuous_cols) >= 2:
            x_col = st.selectbox("Select First Numerical Column", continuous_cols, key="corr_x")
            y_col = st.selectbox(
                "Select Second Numerical Column",
                [col for col in continuous_cols if col != x_col],
                key="corr_y"
            )
            saved_corr = st.session_state["correlation_result"]
            if saved_corr is not None and (saved_corr["column_1"], saved_corr["column_2"]) != (x_col, y_col):
                st.session_state["correlation_result"] = None
            if st.button("Run Correlation Analysis", key="run_correlation"):
                st.session_state["correlation_result"] = None
                corr_data = capped_sample(df[[x_col, y_col]].dropna())
                if (
                    len(corr_data) >= 3
                    and corr_data[x_col].nunique() > 1
                    and corr_data[y_col].nunique() > 1
                ):
                    r, p = pearsonr(corr_data[x_col], corr_data[y_col])
                    if np.isfinite(r) and np.isfinite(p):
                        st.session_state["correlation_result"] = {
                            "column_1": x_col, "column_2": y_col,
                            "correlation": float(r), "p_value": float(p),
                            "sample_size": len(corr_data)
                        }
                        st.write("Pearson Correlation:", round(float(r), 4))
                        st.write("P-Value:", f"{p:.3e}")
                        if len(corr_data) < len(df):
                            st.caption("Correlation is estimated from up to 100,000 sampled complete rows.")
                        scatter_data = capped_sample(corr_data, SCATTER_LIMIT)
                        st.scatter_chart(scatter_data, x=x_col, y=y_col)
                        if len(scatter_data) < len(corr_data):
                            st.caption("Scatter chart displays up to 3,000 representative data points.")
                    else:
                        st.warning("Unable to calculate a finite correlation result.")
                else:
                    st.warning("Select two varying numerical columns with at least three complete rows.")
        else:
            st.info("Correlation requires at least two continuous non-ID numerical columns.")

        # The AI assistant reads the current saved result, not the previous run's local variable.
        correlation_result = st.session_state["correlation_result"]

    with tab4:

        # GenAI Statistical Explanation
        st.subheader("AI Statistical Assistant")

        if st.button("Generate AI Statistical Explanation") and require_ai():


                        # ---- Test results (None -> "Not run", never "unavailable") ----
            if correlation_result is not None:
                correlation_summary = (
                    f"{correlation_result['column_1']} vs {correlation_result['column_2']}: "
                    f"r = {correlation_result['correlation']:.4f}, "
                    f"p = {correlation_result['p_value']:.3e}, "
                    f"n = {correlation_result['sample_size']}"
                )
            else:
                correlation_summary = "Not run"

            chi_result = st.session_state["chi_square_result"]
            t_result = st.session_state["ttest_result"]
            chi_summary = str(chi_result) if chi_result is not None else "Not run"
            t_summary = str(t_result) if t_result is not None else "Not run"

            # ---- Dynamic dataset context (built from the uploaded file) ----
            id_cols = identify_id_columns(df)
            num_cols = [c for c in df.select_dtypes(include="number").columns
                        if c not in id_cols]
            cat_cols = [c for c in df.select_dtypes(exclude="number").columns
                        if c not in id_cols]
            column_types = "\n".join(
                f"- {c} ({df[c].dtype})" for c in df.columns
            )
            sample_rows = df.head(3).to_string(index=False)

            statistical_summary = f"""
            Dataset: {uploaded_file.name}
            Total Rows: {df.shape[0]:,}
            Total Columns: {df.shape[1]}
            Missing Values: {missing_values}
            Duplicate Rows: {duplicate_rows}

            Columns and data types:
            {column_types}

            Identifier columns (not metrics): {id_cols}
            Numerical columns: {num_cols}
            Categorical columns: {cat_cols}

            Sample rows:
            {sample_rows}

            Correlation Analysis: {correlation_summary}
            Chi-Square Analysis: {chi_summary}
            Welch T-Test Analysis: {t_summary}
            """

            prompt = f"""
            You are an expert statistical data analyst.

            Step 1: From the column names and sample rows, briefly infer
            what kind of data this is (for example finance, retail, HR,
            healthcare). Base this ONLY on the columns shown.

            Step 2: Analyze only the verified information below:

            {statistical_summary}

            Rules:
            1. Explain results in simple English.
            2. Never invent statistics or findings.
            3. Mention ONLY columns listed above. Do not use examples
               from other domains or refer to columns that do not exist.
            4. "Not run" means the test was not performed; it does not
               mean the data is unsuitable. Do not report results for it.
            5. Do not interpret a p-value as the probability that the
               null hypothesis is true.
            6. Do not claim correlation proves causation.
            7. Separate observed findings from possible explanations.
            8. For recommendations, name specific tests using the actual
               numerical and categorical columns above.

            Response format:
            1. Statistical Interpretation
            2. Business Insights
            3. Limitations
            4. Recommendations
            """

            with st.spinner("Gemini is analyzing results..."):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite", contents=prompt
                    )
                    st.session_state["statistical_ai_answer"] = response.text
                except (errors.ServerError, errors.ClientError, ValueError) as exc:
                    st.warning(f"Gemini explanation failed: {exc}")

        if st.session_state["statistical_ai_answer"] is not None:
            st.markdown(st.session_state["statistical_ai_answer"])


        # Ask Your Data - GenAI Chatbot
        st.subheader("Ask Your Data")

        user_question = st.text_input(
            "Ask a question about your dataset",
            placeholder="Which columns have missing values?"
        )

        if st.button("Ask AI") and user_question.strip() and require_ai():

            # Generate dataset summary
            numeric_summary = profile_df.describe().to_string() if len(numerical_cols) else "No numerical columns"

            missing_summary = df.isnull().sum().to_string()


            unique_summary = profile_df.nunique(dropna=False).to_string()

            duplicate_summary = profile_df.apply(
                lambda col: col.duplicated().sum()
            ).to_string()


            dataset_info = f"""
            Dataset Name: {uploaded_file.name}
            Profile based on {len(profile_df)} sampled rows if dataset is large.
            Rows: {df.shape[0]}
            Columns: {df.shape[1]}
            Column Names: {df.columns.tolist()}

            Numerical Summary:
            {numeric_summary}

            Missing Values:
            {missing_summary}

            Duplicate Rows:
            {duplicate_rows} (sample count if dataset exceeds 50,000 rows)

            Unique Values Per Column:
            {unique_summary}

            Repeated Values Per Column:
            {duplicate_summary}
            """

            prompt = f"""
            You are a professional data analyst.

            Answer the user's question using ONLY
            the dataset information provided below.

            Dataset Information:
            {dataset_info}

            User Question:
            {user_question}

            Rules:
            - Do not invent data or statistics.
            - If the information is insufficient,
            clearly say what is missing.
            - Give a simple business explanation.
            - Keep the answer clear and concise.
            - Do not recommend deleting duplicate records automatically.
            - Repeated values in individual columns are not necessarily errors.
            """

        
            with st.spinner("Gemini is analyzing results..."):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )
                    
                    st.session_state["ask_data_answer"] = response.text


                except errors.ServerError:
                    st.warning(
                        "Gemini server is temporarily unavailable. "
                        "Please retry later."
                    )

                except errors.ClientError:
                    st.error(
                        "Gemini request failed. "
                        "Check model access and API limits."
                    )
                except (ValueError, TypeError) as exc:
                    st.warning(f"AI could not prepare an answer: {exc}")



        # Display saved Ask Your Data response
        if st.session_state["ask_data_answer"] is not None:
            st.markdown(st.session_state["ask_data_answer"])


        # Dynamic Business Analysis
        st.subheader("Dynamic Business Analysis")

        
        id_columns = identify_id_columns(df)

        category_options_dynamic = [
            col for col in df.columns
            if not pd.api.types.is_datetime64_any_dtype(df[col])
        ]

        if category_options_dynamic:
            category_col = st.selectbox(
                "Select Category Column",
                category_options_dynamic,
                key="dynamic_category"
            )
        else:
            category_col = None
            st.info("No non-ID category columns are available for grouping.")


        
        # Exclude ID columns from numerical metrics
        id_columns = identify_id_columns(df)

        numeric_options = [
            col for col in df.select_dtypes(
                include="number"
            ).columns.tolist()
            if col not in id_columns
        ]


        if numeric_options and category_col is not None:
            numeric_col = st.selectbox(
                "Select Numerical Column",
                numeric_options,
                key="dynamic_numeric"
            )

            operation = st.selectbox(
                "Select Calculation",
                ["mean", "sum", "count"],
                key="dynamic_operation"
            )

            if st.button("Calculate Business Insights"):
                try:
                   result, total_groups = safe_group_analysis(
                        df,
                        category_col,
                        numeric_col,
                        operation,
                        max_groups=50
                    )

                   st.info(
                        f"Total groups: {total_groups:,}. "
                        f"Showing top {len(result):,} groups."
                    )

                   st.subheader("Calculated Results")

                   st.dataframe(
                       result,
                       hide_index=True,
                       use_container_width=True
                   )

                   st.bar_chart(
                            result.set_index(category_col)["Result"]
                   )

                except ValueError as e:
                    st.error(str(e))
        else:
            st.warning("No numerical columns available.")


        # Natural Language Data Analysis
        st.subheader("AI-Powered Business Questions")

        ai_question = st.text_input(
            "Ask a business question",
            placeholder="Which target audience has the highest average ROI?",
            key="dynamic_ai_question"
        )

        if st.button("Analyze Question") and ai_question.strip() and require_ai():

            try:
                # Gemini identifies columns and operation
                query_details = interpret_user_question(
                    client, ai_question, df
                )

                category_col = query_details["category_col"]
                numeric_col = query_details["numeric_col"]
                operation = query_details["operation"]

                # Python calculates actual results
                result = calculate_group_analysis(
                    df,
                    category_col,
                    numeric_col,
                    operation
                )

                # Gemini explains calculated results
                explanation_prompt = f"""
                You are a professional business data analyst.

                User question: {ai_question}

                Verified calculation:
                Grouped by: {category_col}
                Metric: {numeric_col}
                Operation: {operation}

                Results:
                {result.head(20).to_string()}

                Explain the findings in simple English.

                Rules:
                - Use only the calculated results.
                - Do not invent statistics.
                - Do not claim causation.
                - Provide practical business recommendations.
                """

                with st.spinner("AI is generating insights..."):
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=explanation_prompt
                    )

                
                st.session_state["business_ai_answer"] = {
                    "question": ai_question,
                    "category": category_col,
                    "result": result.head(200).rename("Result").reset_index(),
                    "answer": response.text
                }


            except ValueError as e:
                st.warning(str(e))

            except errors.ServerError:
                st.warning(
                    "Gemini is temporarily unavailable. "
                    "Please try again later."
                )

            except errors.ClientError:
                st.error(
                    "Gemini API request failed. "
                    "Check model access or API limits."
                )

            except (json.JSONDecodeError, KeyError, TypeError):
                st.warning(
                    "AI could not understand the question. "
                    "Please rephrase it."
                )
        
        # Display saved AI business results
        if st.session_state["business_ai_answer"] is not None:
            saved = st.session_state["business_ai_answer"]

            st.subheader("Verified Calculation")
            result_display = saved["result"].copy()

            for col in result_display.select_dtypes(include=["object"]).columns:
                result_display[col] = result_display[col].astype("string")

            st.dataframe(
                result_display,
                hide_index=True
            )
            st.markdown(saved["answer"])

else:
    st.session_state["business_ai_answer"] = None
    st.session_state["statistical_ai_answer"] = None
    st.session_state["ask_data_answer"] = None
    st.session_state["previous_dataset_id"] = None
    st.session_state["correlation_result"] = None
    st.session_state["chi_square_result"] = None
    st.session_state["ttest_result"] = None
