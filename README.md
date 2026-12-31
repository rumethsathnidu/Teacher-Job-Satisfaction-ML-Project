# Predicting teacher job satisfaction with TALIS 2024

[Report (PDF)](deliverables/Teacher_satisfaction.pdf) · [Editable report (Word)](deliverables/Teacher_satisfaction.docx) · [Presentation with speaker notes](deliverables/Teacher_satisfaction.pptx) · [Assignment guidelines](assignment-guidelines.md)

**Can a model trained on international survey data predict how satisfied teachers feel in Sri Lanka’s Western Province?** The model predicted an average of **3.04 out of 4** for 47 local teachers. They reported **2.85**. It captured a difference between groups, but its estimates were too similar to identify which teachers felt dissatisfied.

## What the model missed

The strongest clue was whether a teacher would choose teaching again. Adding teaching experience and school level made little difference to the prediction error in either test.

Among teachers who would choose another career, the model predicted **2.72** in both samples. The [reported averages](results/tables/career_comparison.csv) were **2.74** in the international test and **2.43** in Western Province.

![Among teachers who would choose another career, the model overestimated local satisfaction by 0.29 points.](results/figures/06_reported_predicted.png)

In that group, 13 of 21 local teachers (61.9%) gave a low rating of 1 or 2, compared with 2,098 of 6,926 (30.3%) in the TALIS test. The [estimated gap](results/tables/career_transfer.csv) was 31.6 percentage points, with an exploratory 95% interval of 9.4 to 51.9 points. The local survey used a small convenience sample, and 42 of 47 teachers worked in urban schools. These results cannot represent Sri Lanka as a whole.

**What schools can do.** Ask about current satisfaction and career preference separately. Eight local teachers who would choose another career still felt satisfied. Two who would teach again felt dissatisfied. Using one answer to infer the other would misread **10 of 47** responses.

## How the model performed

The target was a satisfaction rating from 1 to 4. The model estimated the average rating for teachers with the same three answers. I [compared](results/tables/validation.csv) linear regression, a decision tree and a random forest across five validation rounds, keeping each education system together. The [100-tree random forest](models/model.json) had the lowest average error by a narrow margin.

I trained it on 78,724 responses from 42 education systems. I then used the same model on 11 other TALIS systems and in Western Province, with no local training or tuning.

| Test | Responses | One average for everyone (RMSE) | Career answer alone (RMSE) | Forest RMSE | Forest MAE | Forest R² |
|---|---:|---:|---:|---:|---:|---:|
| [TALIS](results/tables/talis_metrics.csv) | 31,897 | 0.6449 | 0.5881 | 0.5897 | 0.512 | 0.155 |
| [Western Province](results/tables/local_metrics.csv) | 47 | 0.7503 | 0.6101 | 0.6097 | 0.541 | 0.204 |

Mean absolute error (MAE) is the average number of rating points missed. Root mean squared error (RMSE) gives more weight to larger mistakes. Lower is better for both. R² indicates how much variation the model explains. The forest reduced RMSE compared with using the training average for everyone. Its local advantage over the career answer alone was just [0.0004 points](results/tables/local_intervals.csv).

### What does accuracy mean here?

The model produced decimal estimates. As a separate check, I rounded them to the nearest survey rating. **Every estimate rounded to 3.** This matched 24 of 47 local answers and missed the other 23, including all 15 teachers who reported dissatisfaction. Always choosing 3 would give the same accuracy.

| Test | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Confusion matrix |
|---|---:|---:|---:|---:|---|
| [TALIS](results/tables/talis_rounded_metrics.csv) | 57.66% | 33.25% | 57.66% | 42.18% | [Counts](results/tables/talis_confusion.csv) |
| [Western Province](results/tables/local_rounded_metrics.csv) | 51.06% | 26.08% | 51.06% | 34.52% | [Counts](results/tables/local_confusion.csv) |

Each rating contributes to the weighted scores in proportion to how often teachers gave it. Undefined ratios count as zero. Section 6.3 of the report explains how to read both matrices.

## Evidence for the assignment

The nine report sections follow the marking scheme. Page numbers refer to the printed pages after the introductory material.

| Section | Pages | What to look for |
|---|---:|---|
| 1. Problem and research question | 1 | The decision facing school leaders and three testable expectations |
| 2. Dataset selection and understanding | 2 | The two surveys, original question codes and four-point scale |
| 3. Scientific methodology | 3 | How whole education systems were reserved for testing and how uncertainty was measured |
| 4. Data preparation and exploratory analysis | 4–5 | [TALIS screening](results/tables/talis_flow.csv), [local screening](results/tables/local_flow.csv) and [sample differences](results/tables/sample_mix.csv) |
| 5. ML algorithms and implementation | 6 | Three candidate models and the [12 possible input combinations](results/tables/profile_scores.csv) |
| 6. Model evaluation and evidence | 7–9 | International and local errors, [sensitivity checks](results/tables/local_sensitivity.csv) and rounded predictions |
| 7. Quality and originality of the finding | 10–11 | Why the same career answer can imply different satisfaction levels and what [workload stress](results/tables/stress_diagnostic.csv) may reveal |
| 8. Impact and practical significance | 12 | The 10 survey mismatches and a proposed school pilot |
| 9. Conclusion, limitations and references | 13–14 | Answers to the research question, limits on generalisation and sources |

Slides 1–12 present the study and its implications. Slides 13–15 provide the detailed scores and confusion matrices for questions.

## Explore the repository

The three notebooks include saved outputs so you can read the analysis without the raw surveys.

1. [Prepare TALIS and design the study](notebooks/01_talis_design.ipynb) explains the questions, eligibility checks and split by education system.
2. [Train and interpret the model](notebooks/02_train_and_interpret.ipynb) compares the algorithms, saves the model and examines errors in the international test.
3. [Test in Western Province](notebooks/03_sri_lanka_test.ipynb) checks the saved model, matches the survey questions and compares predictions with local ratings.

| Location | Contents |
|---|---|
| `deliverables/` | PDF and Word reports, plus the PowerPoint presentation |
| `notebooks/` | Three executed notebooks in study order |
| [src/study.py](src/study.py) | Shared code for scoring, estimating uncertainty and plotting |
| `models/` | Saved model and [training settings](models/model.json) |
| `results/figures/` and `results/tables/` | Six figures and the supporting aggregate CSV tables |
| [verify.py](verify.py) | Checks for the saved analysis and deliverables |

## Check the saved results

Use Python 3.12 and the [pinned dependencies](requirements.txt). Run from the project root of a trusted clone or extracted submission. The checker loads a saved joblib model.

```bash
python3 -m pip install -r requirements.txt
python3 -B verify.py --submission
```

This checks the model file, notebook outputs, subgroup results and reported scores without opening any raw survey records.

## Reproduce the analysis with the original surveys

The source data and processed records stay outside Git and the submission ZIP. Keep individual responses private. For a full rerun, create the following local paths and keep both exports unchanged.

- **International data.** Download the combined teacher CSV, release 3.2, from the [OECD TALIS 2024 database](https://www.oecd.org/en/data/datasets/talis-2024-database.html). Place it at `data/raw/talis/ttgintt4.csv`. Screening retained 110,621 of 278,383 records, including only classes with a reported positive share of students with special educational needs.
- **Western Province data.** I helped collect responses to this anonymous survey. With authorised access, place the single original Excel workbook in `data/raw/sri_lanka/`. It uses `Sheet0`, two header rows and 63 columns. Of 227 submissions, 52 consenting respondents completed the satisfaction branch. Five had less than six months of experience, leaving 47 for the test.

Use a Jupyter Python 3 kernel with the same dependencies. To reproduce only the international study, run notebooks 01 and 02 in order. For the full study, run the following commands.

```bash
python3 -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=600 notebooks/0*.ipynb
python3 -B verify.py
```

Rerunning updates the notebooks, model, tables and figures. The Word, PDF and PowerPoint files are separate exports. Full verification refits the model and checks the predictions against the survey records.

The presentation cover uses an AI-generated illustration of a fictional teacher. No participant images were used.
