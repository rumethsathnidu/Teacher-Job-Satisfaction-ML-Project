# Predicting teacher job satisfaction with TALIS 2024

[Read the report](deliverables/Teacher_satisfaction.pdf) · [Word version](deliverables/Teacher_satisfaction.docx) · [Presentation](deliverables/Teacher_satisfaction.pptx) · [Assignment guidelines](assignment-guidelines.md)

**How accurately can five survey inputs predict a teacher’s job satisfaction rating?** The international classifier matched 22,135 of 31,897 ratings (69.40%). The three-input classifier always predicted 3 (“Agree”). That majority rule matched 18,393 responses (57.66%). That difference amounts to 3,742 more exact matches, or 11.73 percentage points using the unrounded rates.

## International comparison

[One-page comparison](experiments/extra_inputs/International_comparison.pdf) · [Editable comparison](experiments/extra_inputs/International_comparison.docx) · [Notebook 04](notebooks/04_international_comparison.ipynb)

The comparison is exploratory because the analysis reused the international test sample. The Western Province data lack the two extra questions on stress at work and enjoyment of working at the school. Only the original three-input model was tested locally.

**Exact ratings.** Adding both questions reduced mean absolute error from 0.512 to 0.401 points. Rounded regression matched 69.02% of ratings, and a four-class classifier matched 69.40%. Adding only school enjoyment to the three inputs gave 69.31% (22,108 matches). Stress added just 27 matches. The enjoyment and overall satisfaction items share a question block and overlap in meaning, which may explain some of the gain.

**Low satisfaction.** The binary task groups ratings 1–2 against 3–4. Only 2,897 test respondents gave low ratings. Class weights give low ratings more influence during training. The five-input weighted classifier produced the following results.

| Cutoff | Detected | False alarms | Recall | Precision | F1 | Binary accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Default 0.500 | 2,352 | 5,796 | 81.19% | 28.87% | 42.59% | 80.12% |
| Tuned 0.741 | 1,572 | 1,945 | 54.26% | 44.70% | 49.02% | 89.75% |

The cutoff maximised F1 on training predictions from five folds grouped by education system. The higher cutoff avoided 3,851 false alarms but missed 780 additional low ratings. Always predicting satisfaction gave 90.92% binary accuracy and zero recall. Binary accuracy cannot be compared directly with exact matches on the four-point scale.

See [four-rating results](experiments/extra_inputs/comparison.csv), [binary baselines](experiments/extra_inputs/binary_test.csv), [weighted models](experiments/extra_inputs/weighted_test.csv) and [cutoff selection](experiments/extra_inputs/weighted_thresholds.csv). Report section 6.1 and slides 12–14 explain the comparison. Slides 16–18 give the original model's supporting results.

## Three shared inputs and the Western Province test

**Can a model trained on international data tell which teachers are dissatisfied in Sri Lanka’s Western Province?** All 12 possible scores rounded to 3, making low ratings impossible to detect by rounding. The unrounded scores separated teachers by career preference.

### Local findings

The model predicted an average of **3.04 out of 4** for 47 local teachers. They reported **2.85**. The most useful question was “Would you choose teaching again?” Adding teaching experience and school level barely changed the results.

Among teachers who answered “no”, [61.9% locally and 30.3% internationally](results/tables/career_comparison.csv) rated their satisfaction 1 or 2 out of 4. Only 21 local teachers answered “no”, so the size of that gap is uncertain.

**Career preference helped.** Flagging teachers who would choose another career classified **37 of 47 correctly (78.7%)**, versus 32 of 47 (68.1%) for calling everyone satisfied. It found 13 of 15 dissatisfied teachers (86.7% recall). Of the 21 teachers flagged, 13 reported low satisfaction (61.9% precision). Eight flags were false alarms and two low ratings went undetected.

**A separate cutoff check gave identical flags.** The [analysis](experiments/extra_inputs/score_cutoff.py) pooled out-of-fold regression predictions for the 42 TALIS training systems. The midpoint of the interval maximising low-rating F1 was 3.0314. The [fixed cutoff](models/score_cutoff.json) flags scores below this value on the 1–4 scale. The highest “no” score was 2.7731 and the lowest “yes” score was 3.2964. The rule and cutoff therefore agree for all 12 profiles. This was an exploratory check after seeing the local findings. No local outcomes entered cutoff selection. See the [counts for both test samples](results/tables/score_cutoff.csv).

### Testing the three-input regression

I compared [three models](results/tables/validation.csv) using 78,724 responses from 42 education systems in the OECD Teaching and Learning International Survey (TALIS). A random forest had the lowest average error by a small margin. I tested it in 11 other systems, then used it in Western Province without retraining.

| Test | Responses | Average error in points (MAE) | RMSE | Exact matches after rounding |
|---|---:|---:|---:|---:|
| [TALIS](results/tables/talis_metrics.csv) | 31,897 | 0.51 | 0.590 | [57.66%](results/tables/talis_rounded_metrics.csv) |
| [Western Province](results/tables/local_metrics.csv) | 47 | 0.54 | 0.610 | [51.06%](results/tables/local_rounded_metrics.csv) |

The model missed by about half a point on average (MAE). RMSE gives larger mistakes more weight. Lower values are better for both. Every prediction rounded to 3, so the match rates simply show how many teachers chose 3. Page 8 explains accuracy, precision, recall and F1.

The local sample was small and 42 of 47 teachers worked in urban schools. These results cannot represent all of Sri Lanka.

## Evidence for the assignment

The [report](deliverables/Teacher_satisfaction.pdf) follows all nine marking criteria. Use the printed page numbers.

| Section | What it covers | Page |
|---|---|---:|
| 1 | Problem and research question | 1 |
| 2 | The two datasets and the satisfaction scale | 2 |
| 3 | How I trained and tested the model | 3 |
| 4 | Data cleaning and early patterns | 4 |
| 5 | Model comparison and selection | 5 |
| 6 | International comparison and the three-input model in both samples | 6–8 |
| 7 | What the comparison revealed | 9 |
| 8 | How schools could use the findings | 10 |
| 9 | Conclusion, limitations and references | 11 |

## Explore the analysis

The notebooks include their results. Read them in order.

1. [Prepare the TALIS data](notebooks/01_talis_design.ipynb)
2. [Train and compare models](notebooks/02_train_and_interpret.ipynb)
3. [Test the model in Western Province](notebooks/03_sri_lanka_test.ipynb)
4. [Compare additional inputs, class weights and cutoffs](notebooks/04_international_comparison.ipynb)

The [shared code](src/study.py) and [model settings](models/model.json) explain how the study works. Figures and summary tables are in `results/`.

### Western Province survey data

The local working copy of `data/processed/sri_lanka.csv` contains the 47 eligible responses from the survey collected by W. B. S. Perera and K. K. G. R. Sathnidu in Western Province, Sri Lanka. The de-identified extract is sorted by the four fields below. Repeated rows represent separate responses.

| Field | Meaning |
|---|---|
| `experience` | Years of teaching experience, grouped as up to 5, 6–10 or over 10 |
| `level` | Primary or secondary school |
| `choose_again` | Whether the teacher would choose teaching again |
| `score` | Reported job satisfaction from 1 (very dissatisfied) to 4 (very satisfied) |

To reproduce the local predictions, match the first two fields to [the model predictions](results/tables/profile_scores.csv) and select the `Yes` or `No` column using `choose_again`. The original workbook remains private. The submission ZIP excludes the entire data directory. Share the ZIP only, as the full project folder contains restricted survey data.

<details>
<summary>Check the results or rerun the notebooks</summary>

Use Python 3.12. From a trusted copy of the project, run these commands to check the saved results without the raw surveys.

```bash
python3 -m pip install -r requirements.txt
python3 -B verify.py --submission
```

A full rerun needs the original files. Keep the Western Province workbook private.

- The [OECD TALIS 2024](https://www.oecd.org/en/data/datasets/talis-2024-database.html) combined teacher file (release 3.2) is tracked with Git LFS. If your clone contains only a pointer at `data/raw/talis/ttgintt4.csv`, install [Git LFS](https://git-lfs.com/) and run `git lfs pull`. You can also download the CSV from the OECD and put it at that path.
- If authorised, put the original Western Province Excel workbook in `data/raw/sri_lanka/`. It must contain `Sheet0` with two header rows and 63 columns.

For TALIS alone, run notebooks 01, 02 and 04. The follow-up regenerates the three international model files in `models/` and CSV results in `experiments/extra_inputs/`. The original model stays in `models/satisfaction.joblib`. To rerun both studies with the same Python environment, use the commands below. They update the notebooks, model and results. The report and slides are separate files.

```bash
python3 -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=600 notebooks/0*.ipynb
python3 -B experiments/extra_inputs/score_cutoff.py
python3 -B verify.py
```

</details>

The presentation cover uses an AI-generated illustration of a fictional teacher.
