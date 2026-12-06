# Work-Duration Prediction: Daily AI Tool Query Count

## Project overview

This project investigates whether the number of AI-tool queries made during work can be predicted from characteristics of the workday. Despite the assignment title, **the response variable is the daily count of AI-tool queries, not work duration**. Because the response is a non-negative integer count, the notebook implements a **Poisson regression model with maximum likelihood estimation (MLE) and gradient ascent written from scratch in NumPy**. A scikit-learn linear regression model serves as the baseline.

The analysis follows the assignment's four parts: (a) data collection and feature engineering, (b) exploratory data analysis, (c) model specification and manual parameter estimation, and (d) test-set prediction and comparison.

## Files

- `Work_Duration_Prediction_Samriddh.html` — exported Jupyter notebook containing the code, outputs, figures, and model comparison. **This HTML export is for viewing; to rerun cells, use the original `.ipynb` notebook.**
- `Raw_Data_AIQ.xlsx` — expected input workbook (not included with this README). The notebook reads its `raw_data` worksheet.
- `README_Work_Duration_Prediction.md` — project documentation.

## Data collection and feature engineering

The notebook reads the Excel workbook and filters records to **13–26 September 2026**, a 14-day period. The source data contains individual AI-query records, which are aggregated into one observation per date. The resulting modelling dataset contains **14 daily observations**.

| Field | Role | Construction and rationale |
| --- | --- | --- |
| `date` | Identifier | Calendar date of the workday; used for filtering, aggregation, and time-series visualization. |
| `ai_query_count` | Target | Number of source records for a given date; represents the number of AI-tool queries that day. |
| `task_novelty` | Predictor | Average task-novelty score across the day's records. Unfamiliar tasks may lead to more AI assistance. |
| `Sleep_hours` | Predictor | First recorded sleep-hours value for each date. Sleep may relate to concentration and the need for assistance. |
| `primary_task_type` | EDA-only feature | Most frequently recorded task type on a given date. Different kinds of work may require different levels of AI support. |

The final Poisson and linear models use **`task_novelty` and `Sleep_hours` only**. The notebook does not use work mode, meeting minutes, or peer-help count in its final models; these fields should not be described as fitted predictors. Work mode segmentation, specifically requested in the assignment, is not implemented in the supplied notebook's time-series plot.

**Data provenance:** The assignment requires each student to collect and model their own data. This README describes the supplied notebook and does not independently verify whether the source records were collected prospectively or by two participants.

## Exploratory data analysis

The notebook performs basic data validation and produces:

1. Daily AI-query count plotted against date.
2. Histogram of daily AI-query counts.
3. Scatter plot of sleep hours versus daily query count.
4. Scatter plot of average task novelty versus daily query count.
5. Box plot of query count by primary task type.

The observed target statistics reported in the notebook are:

| Statistic | Value |
| --- | ---: |
| Mean daily query count | 5.0000 |
| Sample variance | 0.3077 |
| Variance-to-mean ratio | 0.0615 |

The variance is much smaller than the mean, indicating **underdispersion** in this small sample. Poisson regression remains a reasonable simple count-model baseline, but its equidispersion assumption (conditional variance equal to conditional mean) should be treated cautiously. A Negative Binomial model is generally used for **overdispersion**, so it is not an obvious improvement for these observed summary statistics.

## Model: Poisson regression

For day `i`, the model assumes:

Y_i given x_i follows a Poisson distribution with mean lambda_i.

    lambda_i = exp(x_i^T beta)

Here `x_i` includes an intercept, standardized task novelty, and standardized sleep hours. The log link ensures the predicted mean count is strictly positive.

### Log-likelihood

For independent daily counts, the Poisson log-likelihood is:

    log_likelihood(beta) = sum over i of [y_i * (x_i^T beta) - exp(x_i^T beta) - log(y_i!)]

The notebook computes `log(y_i!)` with Python's `math.lgamma(y_i + 1)`.

### Gradient derivation

Writing `eta_i = x_i^T beta` and `lambda_i = exp(eta_i)`, differentiation gives:

    derivative for beta_j = sum over i of x_ij * (y_i - lambda_i)

In matrix form:

    gradient = X.T @ (y - exp(X @ beta))

The notebook verifies this analytical gradient against a finite-difference numerical approximation.

### Manual gradient ascent

Coefficients are initialized to zero and updated iteratively:

    beta_next = beta_current + learning_rate * (X.T @ (y - exp(X @ beta_current))) / n

The notebook uses a learning rate of `0.001`, up to `20,000` iterations, and a parameter-change tolerance of `1e-8`. It also checks for non-finite or excessively large coefficients. **No built-in Poisson/GLM fitting function is used.**

On the full 14-day dataset, the notebook reports:

| Parameter | Estimate |
| --- | ---: |
| Intercept | 1.60903712 |
| Standardized task novelty | 0.00210539 |
| Standardized sleep hours | -0.02817193 |

These are **full-data descriptive estimates**, not the coefficients used for held-out evaluation. A positive novelty coefficient suggests a very small increase in the predicted query rate with higher novelty; the negative sleep coefficient suggests a small decrease with more sleep. With only 14 days, these effects should not be treated as reliable causal findings.

## Train/test evaluation

The notebook uses `train_test_split(test_size=0.20, random_state=42)` to create **11 training observations and 3 test observations**. The Poisson coefficients are refitted on the training subset. The linear regression baseline is fitted using `sklearn.linear_model.LinearRegression` with the same two predictors.

The Poisson model predicts the expected count `exp(X_test @ beta_train)`. The linear model predicts an unrestricted real-valued number. Neither set of mean predictions is rounded for MAE calculation.

### Evaluation metrics

**Mean Absolute Error (MAE)** measures the average absolute difference between actual and predicted counts:

    MAE = sum(abs(actual_i - predicted_i)) / number_of_test_days

**Mean Poisson Deviance** assesses the fit of positive predicted count means:

    Mean Poisson Deviance = (2 / m) * sum[y_i * log(y_i / predicted_i) - (y_i - predicted_i)]

where the term `y_i * log(y_i / predicted_i)` is treated as zero when `y_i = 0`.

### Results reported by the notebook

| Metric | Manual Poisson regression | Linear regression |
| --- | ---: | ---: |
| Test MAE (lower is better) | **0.9373** | 0.9907 |
| Test mean Poisson deviance (lower is better) | **0.2134** | 0.2346 |

Actual test counts are `[5, 4, 5]`. The notebook reports Poisson expected counts of approximately `[4.480, 5.421, 4.128]` and linear predictions of `[4.435, 5.422, 4.015]`.

On this particular split, Poisson regression performs slightly better on both metrics. Its log link also guarantees positive expected counts. Linear regression has no such constraint and may produce negative predictions on other inputs. Both approaches can yield non-integer *expected* counts; that is not inherently a problem when predicting conditional means.

## Requirements

- Python 3.10 or newer (a compatible Python 3 installation is sufficient)
- Jupyter Notebook or JupyterLab to rerun the original notebook
- `numpy`
- `pandas`
- `matplotlib`
- `openpyxl` (to read Excel)
- `scikit-learn` (for the split and linear regression baseline)

Install packages using:

```bash
python -m pip install numpy pandas matplotlib openpyxl scikit-learn notebook
```

## How to run

1. Place the original `.ipynb` notebook and `Raw_Data_AIQ.xlsx` in a working folder. If only the HTML export is available, it can be viewed in a browser, but is not a directly executable notebook.
2. Start Jupyter with `jupyter notebook` and open the `.ipynb` file.
3. Update the workbook-loading cell to point to your local data file. For a workbook in the notebook folder, use:

   ```python
   read_raw_data = pd.read_excel("Raw_Data_AIQ.xlsx", sheet_name="raw_data")
   ```

4. Confirm that the worksheet contains the columns `date`, `task_novelty`, `Sleep_hours`, and `task_type`, with one row per AI-query record. Check that dates cover the required period and that daily counts are represented correctly.
5. Run the notebook cells from top to bottom. The code aggregates daily observations, creates plots, derives and checks the gradient, fits the manual Poisson model, and compares test predictions with linear regression.
6. Review the displayed figures, coefficient estimates, convergence information, and test metrics.

## Important limitations and reproducibility notes

- **Very small sample:** Only 14 daily observations are available, with three held-out test days. The reported comparison is sensitive to the split and should not be generalized broadly.
- **Preprocessing leakage:** The supplied notebook computes standardization means and standard deviations on all 14 observations *before* splitting. For a rigorous held-out evaluation, fit the scaling statistics on the training subset only and apply them to the test subset; rerun both models afterward. The results above are the notebook's existing outputs and may change after this correction.
- **Model assumptions:** The observed variance-to-mean ratio is far below one. This challenges the usual Poisson equidispersion assumption and motivates cautious interpretation.
- **Feature availability:** `primary_task_type` is visualized but not included in the fitted models. Work mode, meeting minutes, and peer help are not included in the final model.
- **Assignment alignment:** The time-series figure is not segmented by work mode, although the assignment requests that visualization. Add it if work-mode data is available.
- **Aggregation convention:** Daily query counts are computed by counting rows. This is valid only if each source row corresponds to one AI query. Days with no rows would be absent rather than represented as zero and should be added explicitly if applicable.
- **Individual work:** Each student should collect and analyse their own data; this project should not be presented as evidence of a second participant's observations.

## Conclusion

This project demonstrates a manual Poisson MLE implementation for predicting daily AI-tool query counts using task novelty and sleep hours. The model's analytical gradient is checked numerically, and its held-out predictions are compared with a linear regression baseline. In the notebook's reported three-day test set, Poisson regression yields marginally lower MAE and mean Poisson deviance. The result is exploratory because of the small sample, observed underdispersion, and preprocessing leakage noted above.
