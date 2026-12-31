# Discovering and Proving a Meaningful Finding Using Machine Learning

> This working summary follows the supplied assignment text. **[missing]** indicates omitted text in the supplied copy. Total marks are 20. See the [project guide](README.md#evidence-for-the-assignment) for the evidence against each criterion.

## Objective

The purpose of this assignment is to apply **[missing]**. Go beyond applying an algorithm and reporting its accuracy:

1. Identify an important problem.
2. Collect or identify a suitable dataset.
3. Apply appropriate ML techniques.
4. Discover a finding that could have a **[missing]**.

The most important part is your **[missing]**. A good project should answer the question: **[missing]**. Your conclusion must show how your ML analysis provides evidence for your finding.

**Marks:** Report 15, Presentation 5

---

## 1. Identify a real-world problem

Choose a meaningful problem with practical or social importance that can be investigated using data and ML, and that has enough data available.

Example questions:

- Can we predict which students are at risk of failing a course?
- Which factors contribute most to student dropout?
- Can we predict house prices more accurately using location, size and other characteristics?
- Can ML predict traffic congestion from weather, time, road conditions and historical traffic?
- Which factors are associated with employee turnover?
- Can ML help predict whether a patient is at high risk of a disease?
- Can we predict crop yields from rainfall, temperature, soil and agricultural data?
- Can ML identify fraudulent financial transactions?
- Can we predict customer churn and determine why customers leave?
- Which factors contribute most to energy consumption?
- Can ML detect spam or misleading online content?
- Can we predict loan default and identify the strongest predictors of financial risk?

## 2. Find and understand a suitable dataset

### Two kinds of dataset are required

1. **Primary:** a dataset you have collected yourself.
2. **Secondary:** one or more datasets from credible sources, such as government open-data portals, international organisations, research repositories, institutional datasets, Kaggle (verified sources only) or the UCI Machine Learning Repository.

### Explain your data

- Where it came from
- What it represents
- Number of observations and variables
- Meaning of important variables
- Target variable, if applicable
- Data types
- Missing values and potential data-quality problems
- Why it suits your research question

Understand the data before training any model.

### Authenticity rules

The data must come from a genuine collection process or a recognised, credible source. **Do not** manually create records, alter observations to get a desired result, or generate artificial data to improve model performance.

You should be prepared to:

- Identify and cite the original source.
- Explain how the data was collected, where that information is available.
- Show that the dataset is appropriate for the research question.
- Document the original variables and observations.
- Clean and preprocess the data appropriately.
- Handle missing values, outliers and inconsistencies scientifically.
- Maintain the integrity of the original data.
- Clearly separate the original data from your preprocessing.

An imperfect real-world dataset is fine. Investigate it honestly and report what it can genuinely tell you. A strong project might reveal an unexpected relationship, identify a risk factor, improve prediction, challenge an assumption or uncover a useful pattern. Support the finding with evidence and acknowledge the data's limitations.

## 3. Follow a scientific approach

Start with a clearly defined research question or hypothesis. The suggested process diagram is **[missing]**.

Example:

- **Question:** Can student engagement variables predict academic failure?
- **Hypothesis:** Students with low attendance and low engagement are significantly more likely to fail.

Your methodology must be transparent and reproducible. Justify every algorithm you select.

## 4. Select suitable ML algorithms

Choose algorithms that suit your problem and data. Comparing several models is preferred over relying on one.

| Type | Examples |
|---|---|
| Classification | Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Neural Networks |
| Regression | Linear Regression, Random Forest Regression, Gradient Boosting |
| Clustering | K-Means, Hierarchical Clustering, DBSCAN |
| Forecasting | Suitable forecasting methods and ML-based approaches |

Examples of evaluation metrics include accuracy, precision, recall, F1-score, ROC-AUC, MAE, RMSE and R².

The metric must match the problem. Accuracy alone can mislead when classes are highly imbalanced.

## 5. Discover a significant finding

"Random Forest achieved 92% accuracy" is a model result, not necessarily a research finding. Explain what the data reveals about the real-world problem.

> *Example:* Attendance below a particular level, combined with declining assessment participation, was strongly associated with academic failure. Institutions could use this to identify vulnerable students earlier and support them before final exams.

Where appropriate, strengthen your evidence with:

- Feature importance or SHAP values
- Statistical tests and confidence intervals
- Subgroup analysis
- Cross-validation
- Visualisations

Prediction alone does not establish causation.

## 6. Demonstrate the impact

Explain:

- Who could benefit?
- What decision could be improved?
- What could change because of this discovery?
- Could it save money, time, resources or lives?
- Could it improve education, healthcare, agriculture, business, transport or society?
- Could it lead to a new intervention, policy, system or decision-making process?

Connect the technical result to a real-world outcome.

> *Example:* The model's greater value is identifying at-risk students early enough for educators to act. If validated on more student cohorts, it could support an early-warning system that reduces failure rates.

## 7. Final report structure (15 marks)

The brief suggests an approximate report structure. The outline itself is **[missing]**.

### Suggested report marking scheme

Individual mark allocations are **[missing]**.

| Criterion | Marks |
|---|---|
| Problem definition and research question | [missing] |
| Dataset selection and understanding | [missing] |
| Scientific methodology | [missing] |
| Data preparation and exploratory analysis | [missing] |
| Appropriate ML algorithms and implementation | [missing] |
| Model evaluation and evidence | [missing] |
| Quality and originality of the finding | [missing] |
| Impact and practical significance | [missing] |
| Conclusion, limitations and references | [missing] |
| **Total** | **15** |

## 8. Presentation (5 marks)

Each student must present the project, covering:

- The problem
- Research question or hypothesis
- Dataset
- Methodology
- ML algorithms
- Important results
- Limitations and future work

### Presentation marking scheme

Individual mark allocations are **[missing]**.

| Criterion | Marks |
|---|---|
| Clarity and organization | [missing] |
| Technical understanding | [missing] |
| Results and visualisations | [missing] |
| Explanation of the key finding | [missing] |
| Explanation of real-world impact and delivery | [missing] |
| **Total** | **5** |

## Final expectation

You are being asked to conduct a small scientific investigation. A successful project should demonstrate **[missing]**.

Your finding should be a meaningful, well-supported insight from your analysis. The strength of the project depends on **[missing]**, not simply on achieving the highest accuracy.
