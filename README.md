# AI Data Analyst

This upgraded project is based on the original 1,154-line `app(1).py`, keeping the same four Streamlit tabs and the existing Gemini-powered analysis workflow.

## Start on Windows (VS Code Terminal)

1. Extract the ZIP to a new folder. Keep your original project as backup.
2. Copy your existing `.env` file from your original project into this folder, or create one using `.env.example`. Set `GEMINI_API_KEY` to your own secret key. Never share this file.
3. Run:

   ```powershell
   py -m pip install -r requirements.txt
   py -m streamlit run app.py
   ```

4. Upload your CSV or Excel file.
5. Test Data Overview, Visualizations, Chi-Square, T-Test, Correlation, and Gemini Assistant with a small dataset first.

The non-AI tabs work without an API key. AI buttons need the key and an available Gemini model. If the model `gemini-3.5-flash-lite` is unavailable for your account, set the correct available model name in the existing `generate_content` calls in `app.py`.

## Project features

- **Data Overview**: preview, missing values, duplicate rows, column types, data quality CSV, data type and date checks.
- **Visualizations**: numeric histogram and categorical bar chart.
- **Statistical Analysis**: Chi-Square with Cramér's V, Welch's independent T-test, Pearson correlation and a capped scatter chart.
- **AI Business Assistant**: Gemini explanations of verified statistical results, dataset summary Q&A, grouped numerical calculations and natural-language grouped business questions.

## Large file safeguards

- For >50,000 rows, duplicate counts and number of unique values in the profile are based on a **50,000-row reproducible sample**, not exact full-data totals.
- Histograms, Chi-Square, T-Test and correlation use at most **100,000 rows**. Statistical p-values describe those selected samples, not necessarily the full dataset.
- Scatter charts display at most **3,000 points** to reduce browser freezes.
- Full-data grouped business calculations remain exact for selected columns, capped at 5,000 grouping categories.
- Preview and business charts have display-size limits; the original uploaded dataset is not modified.
- For very large files memory usage can still be substantial because the full CSV is loaded into pandas. Use a smaller data extract if RAM is limited.

## Statistical notes (for viva)

- **Chi-Square** checks for an association between categorical variables; **Cramér's V** (0 to 1) measures association strength.
- **Welch's T-Test** compares the means of two independent groups; the p-value addresses evidence against equal means, not the likelihood the hypothesis is true.
- **Pearson r** (−1 to +1) measures linear association between numeric variables; correlation does not prove causation.
- Avoid using identifier columns such as `Campaign_ID` or `vehicle_reference` as numerical business metrics.
- The Gemini assistant interprets numeric summaries or verified Python calculations. It does not directly train a custom ML model.

## Presentation demo order

1. State the problem: making diverse tabular datasets easier to explore and interpret.
2. Upload a manageable example CSV.
3. Explain Data Overview and a chart.
4. Run one relevant statistical test and interpret its output.
5. Ask an AI business question: Gemini chooses the columns and operation, Python computes the actual result, and Gemini explains it.
6. State limitations: dataset quality, API availability, sampling of large datasets, and statistical assumptions.

## Important

This version passed Python syntax compilation and selected helper-function tests. A full end-to-end Streamlit/browser/Gemini session has **not** been run in this environment. Validate it locally before presenting.
