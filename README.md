# Predicting teacher job satisfaction

[Read the report](deliverables/Teacher_satisfaction.pdf) · [Edit the report](deliverables/Teacher_satisfaction.docx) · [Present the study](deliverables/Teacher_satisfaction.pptx) · [Assignment guidelines](assignment-guidelines.md)

**Can an international model estimate current teacher satisfaction in Sri Lanka?** A random forest estimated a four-point satisfaction response using teaching experience, school level and whether the teacher would choose teaching again. We fitted the model on 78,724 TALIS responses from 42 education systems. We used the same saved model for two separate tests.

| Evaluation | Responses | Training mean RMSE | Career question only RMSE | Forest RMSE | Forest MAE | Forest R² |
|---|---:|---:|---:|---:|---:|---:|
| [11 unseen TALIS systems](results/tables/talis_metrics.csv) | 31,897 | 0.6449 | 0.5881 | 0.5897 | 0.512 | 0.155 |
| [Western Province, Sri Lanka](results/tables/local_metrics.csv) | 47 | 0.7503 | 0.6101 | 0.6097 | 0.541 | 0.204 |

Root mean squared error (RMSE) gives more weight to large misses. Mean absolute error (MAE) measures the average number of points missed. Lower is better for both. R² compares squared errors to predicting the evaluation sample mean.

**Main finding.** The model estimated a higher mean for teachers who would choose teaching again in both tests. Experience and school level added little. Among those who would choose another career, 13 of 21 local teachers gave a low satisfaction rating (61.9%), compared with 2,098 of 6,926 in the TALIS test (30.3%). The [estimated gap](results/tables/career_transfer.csv) was 31.6 percentage points. An exploratory 95% bootstrap interval ran from 9.4 to 51.9 points. The small convenience sample cannot establish a national difference.

**What schools can do.** Ask about current satisfaction and career preference separately. Eight local teachers who would choose another career still felt satisfied. Two who would choose teaching again felt dissatisfied. Equating the two answers would misread 10 of 47 responses. This is a direct survey comparison. The separate rounding check below shows why the model is unsuitable for individual assessments.

![Reported and predicted satisfaction in the two tests](results/figures/06_reported_predicted.png)

## What happens if we round the predictions?

The model estimates a mean score. **Regression is the primary evaluation.** Tables 5.2 and 5.4 of the report and slide 13 include mean squared error (MSE), bias and Spearman rank correlation for both tests. The saved forest used 100 bootstrap trees, a maximum depth of 5, at least 150 responses per leaf, a feature fraction of 0.8, squared error and seed 42. See [model settings](models/model.json).

**Section 5.5 and slides 14–15** examine a separate question. Would rounding the existing predictions to the nearest rating recover each teacher’s answer? No separate classifier was trained.

| Test | Correct / total | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| [TALIS](results/tables/talis_rounded_metrics.csv) | 18,393 / 31,897 | 57.66% | 33.25% | 57.66% | 42.18% | [Counts](results/tables/talis_confusion.csv) |
| [Western Province](results/tables/local_rounded_metrics.csv) | 24 / 47 | 51.06% | 26.08% | 51.06% | 34.52% | [Counts](results/tables/local_confusion.csv) |

All estimates round to 3, the most common training response. A rule that always chooses 3 gets exactly the same results and misses every rating of 1 or 2. In each matrix, rows show reported ratings and columns show predictions. Accuracy counts exact matches. We weight each rating's precision, recall and F1 by its reported count and set undefined ratios to zero. Weighted recall equals accuracy because every response has exactly one label. CSV files store rates as fractions.

## Read the notebooks in order

1. [Study design and TALIS preparation](notebooks/01_talis_design.ipynb) defines the question, explains the score, maps survey codes, checks missingness and reserves entire education systems before exploratory analysis of the training group.
2. [Model selection and international interpretation](notebooks/02_train_and_interpret.ipynb) compares linear regression, a decision tree and a random forest using five-fold grouped validation. It saves the selected pipeline, evaluates on the 11 reserved systems, tests simple benchmarks and investigates the errors by workload stress.
3. [Western Province test](notebooks/03_sri_lanka_test.ipynb) checks the model fingerprint, screens the local survey and compares predictions with actual ratings. It includes uncertainty intervals, a check for repeated answer patterns and an alternative age range. The notebook never refits the model or saves individual responses.

## Evidence for the assignment

### Report · 15 marks

Page references use the printed numbers. The introductory pages use Roman numerals. The report has 18 A4 pages including the cover. Figure 4.2 uses the [sample composition table](results/tables/sample_mix.csv) from notebook 03.

| Criterion | Evidence |
|---|---|
| Problem and research question | Page 1 identifies the decision for school leaders and states the research question and three hypotheses. Table 2.4 defines the four ratings. |
| Dataset selection and understanding | Pages 2–3 cover source, collection, sample sizes, variables, data types and survey wording. [Notebook 01](notebooks/01_talis_design.ipynb) maps the fields and [notebook 03](notebooks/03_sri_lanka_test.ipynb) checks the questionnaire branches. |
| Scientific methodology | Pages 1, 4 and 7–10 explain the hypotheses, holdout by education system, grouped validation, fixed external test and uncertainty. |
| Data preparation and exploration | Pages 2–3 and 5–6, Figures 4.1–4.2, [TALIS filters](results/tables/talis_flow.csv) and [local filters](results/tables/local_flow.csv) cover exclusions, valid extremes, missing responses and duplicates. |
| Algorithms and implementation | Page 4 and [notebook 02](notebooks/02_train_and_interpret.ipynb) justify the three algorithms and document encoding, hyperparameters and selection. |
| Evaluation and evidence | Tables 5.1, 5.2 and 5.4 compare candidate models and benchmarks. [Paired local intervals](results/tables/local_intervals.csv) quantify the size of the gain. Tables 5.7–5.9 cover the separate rounding check. |
| Quality and originality of the finding | Pages 8 and 10 compare all 12 input profiles, [workload subgroups](results/tables/stress_diagnostic.csv), [career groups](results/tables/career_comparison.csv) and [variation across systems](results/tables/career_by_system.csv). |
| Impact and practical significance | Page 12 counts the responses misread by conflating two questions and proposes a school pilot with outcomes to monitor. |
| Conclusion, limitations and references | Pages 9 and 12–14 discuss sample size, urban concentration, alternative eligibility rules, lack of causal evidence, future work and sources. |

### Presentation · 5 marks

| Criterion | Evidence and delivery |
|---|---|
| Clarity and organisation | Slides 1–3 introduce the question. Slides 4–7 explain the international study, 8–11 test transfer and 12 closes with action. |
| Technical understanding | Slides 3–5, 8 and 9 explain validation, benchmarks and the frozen model. Slides 13–15 provide supplementary results for questions. |
| Results and visualisations | Slides 5–7 and 9–11 show model comparisons, workload patterns, group errors and the distribution of ratings. |
| Explanation of the finding | Use slide 10 to compare the 0.29-point error on the rating scale with the 31.6 percentage point gap in the share giving a low rating. The two quantities have different units. |
| Real-world impact and delivery | Slide 12 explains why the two survey questions should stay separate. All slides include speaker notes and sources. Each student must present the work personally. |

The [supplied guidelines](assignment-guidelines.md) give section totals. Some sentences, the detailed report outline and individual mark allocations are blank in the source text. This map follows the visible criteria.

## Project layout

```text
assignment-guidelines.md      Summary of the supplied brief
data/raw/talis/               Combined 2024 teacher CSV, unchanged
data/raw/sri_lanka/           Restricted survey workbook, unchanged
data/processed/               Derived TALIS records only
docs/                         Restricted ethics and questionnaire materials
notebooks/                    Three executed notebooks
src/study.py                  Shared scoring, resampling and plotting functions
models/                       One fitted pipeline and its JSON metadata
results/figures/              Six figures produced by the notebooks
results/tables/               Aggregate data and model comparisons
deliverables/                 Report in Word and PDF, presentation with notes
requirements.txt              Python dependencies
verify.py                     Independent checks of the saved results
```

The submission archive omits `data/` and `docs/`. It includes the executed notebooks and aggregate results. Keep the original survey, its metadata, ethics materials and row-level files private. No access to raw files is needed to read the results.

## Reproduce the analysis

To check the extracted ZIP without access to the source surveys, install the requirements and run `python3 -B verify.py --submission` from the extracted project directory. This checks the saved model fingerprint, notebook outputs, subgroup evidence, report and slide contents. Full reproduction needs the two original data files described below.

Use Python 3.12 and the package versions in `requirements.txt`. Run these commands from the project root in an environment whose Jupyter Python 3 kernel uses those packages. Only load joblib files from a trusted source.

```bash
python3 -m pip install -r requirements.txt
python3 -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=600 notebooks/0*.ipynb
python3 -B verify.py
```

The notebooks overwrite derived results only. To reproduce the international analysis alone, run 01 and 02 in order. The verification script checks the source exports, refits a copy of the estimator and compares every possible input profile. It recomputes regression metrics, rounded-score metrics and both confusion matrices, then checks the notebook outputs, report, slides and speaker notes. The report and slides describe this run and do not regenerate automatically.

### Input provenance and limitations

- **Secondary data.** Use the [OECD TALIS 2024 Database](https://www.oecd.org/en/data/datasets/talis-2024-database.html), combined teacher file, release 3.2. Place `ttgintt4.csv` in `data/raw/talis/`. See the [teacher questionnaire](https://www.oecd.org/content/dam/oecd/en/about/programmes/edu/talis/talis2024questionnaires/TALIS2024TeacherQuestionnaireISCED1-2-3.pdf) and [user guide](https://one.oecd.org/document/EDU/TALIS/GB%282025%299/en/pdf) for the item definitions and coding. TALIS has 278,383 rows and 630 columns before screening. [Filtering](results/tables/talis_flow.csv) retains 110,621 records. These unweighted comparisons describe survey responses. They cannot estimate national prevalence.
- **Primary data.** I helped collect responses to the anonymous Western Province survey. Use the authorised original Excel export in `data/raw/sri_lanka/`, with one workbook, Sheet0, two header rows and 63 columns. The recorded response dates are in 2026 despite the later date in the export name. [Screening](results/tables/local_flow.csv) retains 47 of 227 submissions. Of the 52 who answered the satisfaction question, five had less than six months of teaching experience. The main analysis uses ages 20–60 as specified in the eligibility text. The [sensitivity analysis](results/tables/local_sensitivity.csv) also checks ages 20–50 because the participant materials mention that range.
- **Interpretation.** The local data were previously explored. This test uses no local training or tuning. Both surveys ask about current attitudes, and the career item closely overlaps with satisfaction. The two four-point scales are approximately aligned. The model treats adjacent categories as one point apart. Different wording, recruitment and the urban concentration of the small local sample limit transfer.

<details>
<summary>Cover illustration credit and prompt</summary>

The built-in image generator created the illustration embedded in slide 1 of `deliverables/Teacher_satisfaction.pptx`. It depicts a fictional teacher. No survey records or participant images were used.

> Create a square, edge-to-edge editorial illustration for the cover of a university research presentation on teachers reporting their own job satisfaction in Western Province, Sri Lanka. One contemplative Sri Lankan female teacher in her forties with dark hair in a low bun, wearing a muted ocean teal sari and saffron blouse, seated in a quiet classroom after lessons. Strong three-quarter profile in warm side light, with a thoughtful, engaged expression, pausing with a pen over a pale survey form on a worn wooden desk, a few rows of four small simple empty boxes on the paper hint at the survey. A stack of exercise books, chalkboard, a window opening onto lush tropical leaves and a distant red tiled roof. Frame her head, upper body and pen centrally so a square crop reads clearly. Beautiful sophisticated hand-painted screenprint art, richly textured ink on grainy cream paper, clean decisive silhouettes and expressive human features, limited palette of deep petrol blue, vivid jade, warm burnt orange and sunlit parchment. Quiet warm mood. No text, no typography, no letters, no numbers, no logos or watermarks.

</details>
