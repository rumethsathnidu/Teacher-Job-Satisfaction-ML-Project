# Predicting teacher job satisfaction with TALIS 2024

[Read the report](deliverables/Teacher_satisfaction.pdf) · [Word version](deliverables/Teacher_satisfaction.docx) · [Presentation](deliverables/Teacher_satisfaction.pptx) · [Assignment guidelines](assignment-guidelines.md)

**Can a model trained on international data tell which teachers are dissatisfied in Sri Lanka’s Western Province?** Its predictions showed differences between groups. But when I rounded them to whole scores, the model missed all 15 dissatisfied teachers.

## What I found

The model predicted an average of **3.04 out of 4** for 47 local teachers. They reported **2.85**. The most useful question was “Would you choose teaching again?” Adding teaching experience and school level barely changed the results.

Among teachers who answered “no”, [61.9% locally and 30.3% internationally](results/tables/career_comparison.csv) rated their satisfaction 1 or 2 out of 4. Only 21 local teachers answered “no”, so the size of that gap is uncertain.

**Schools should ask about job satisfaction directly.** Eight local teachers would choose another career but still felt satisfied. Two would teach again but felt dissatisfied. Using career choice alone would misread **10 of 47** responses.

## How I tested it

I compared [three models](results/tables/validation.csv) using 78,724 responses from 42 education systems in the OECD Teaching and Learning International Survey (TALIS). A random forest had the lowest average error by a small margin. I tested it in 11 other systems, then used it in Western Province without retraining.

| Test | Responses | Average error in points (MAE) | RMSE | Exact matches after rounding |
|---|---:|---:|---:|---:|
| [TALIS](results/tables/talis_metrics.csv) | 31,897 | 0.51 | 0.590 | [57.66%](results/tables/talis_rounded_metrics.csv) |
| [Western Province](results/tables/local_metrics.csv) | 47 | 0.54 | 0.610 | [51.06%](results/tables/local_rounded_metrics.csv) |

The model missed by about half a point on average (MAE). RMSE gives larger mistakes more weight. Lower values are better for both. Every prediction rounded to 3, so the match rates simply show how many teachers chose 3. Page 7 explains accuracy, precision, recall and F1.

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
| 6 | Results and prediction errors | 6–7 |
| 7 | What the comparison revealed | 8 |
| 8 | How schools could use the findings | 9 |
| 9 | Conclusion, limitations and references | 10 |

## Explore the analysis

The notebooks include their results. Read them in order.

1. [Prepare the TALIS data](notebooks/01_talis_design.ipynb)
2. [Train and compare models](notebooks/02_train_and_interpret.ipynb)
3. [Test the model in Western Province](notebooks/03_sri_lanka_test.ipynb)

The [shared code](src/study.py) and [model settings](models/model.json) explain how the study works. Figures and summary tables are in `results/`.

### Western Province survey data

The [Sri Lankan test dataset](data/processed/sri_lanka.csv) contains the 47 eligible responses from the survey collected by W. B. S. Perera and K. K. G. R. Sathnidu in Western Province, Sri Lanka. The de-identified extract is sorted by the four fields below. Repeated rows represent separate responses.

| Field | Meaning |
|---|---|
| `experience` | Years of teaching experience, grouped as up to 5, 6–10 or over 10 |
| `level` | Primary or secondary school |
| `choose_again` | Whether the teacher would choose teaching again |
| `score` | Reported job satisfaction from 1 (very dissatisfied) to 4 (very satisfied) |

To reproduce the local predictions, match the first two fields to [the model predictions](results/tables/profile_scores.csv) and select the `Yes` or `No` column using `choose_again`. The original workbook remains private.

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

For TALIS alone, run notebooks 01 and 02. To rerun both studies with the same Python environment, use the commands below. They update the notebooks, model and results. The report and slides are separate files.

```bash
python3 -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=600 notebooks/0*.ipynb
python3 -B verify.py
```

</details>

The presentation cover uses an AI-generated illustration of a fictional teacher.
