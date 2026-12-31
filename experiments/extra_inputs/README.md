# Two extra questions raised international exact-match accuracy to 69.40%

This exploratory follow-up uses the same 78,724 training responses from 42 education systems and 31,897 test responses from 11 other systems as the main study. The test set had already been examined. The original model and the Western Province analysis are unchanged.

The outcome remains the four-point overall job satisfaction rating (TT4G78J). The original inputs are experience band, school level and whether the teacher would choose teaching again. The extra inputs come from the [OECD TALIS 2024 teacher questionnaire, questions 76a and 78e](https://www.oecd.org/content/dam/oecd/en/about/programmes/edu/talis/talis2024questionnaires/TALIS2024TeacherQuestionnaireISCED1-2-3.pdf#page=48). Both use the original ordered answers from 1 to 4.

| Added inputs | Rounded regression accuracy | Classification accuracy | Dissatisfied teachers identified by classifier |
|---|---:|---:|---:|
| None | 57.66% | 57.66% | 0 of 2,897 |
| Stress at work (TT4G76A) | 60.07% | 60.52% | 63 of 2,897 |
| Enjoyment of working at this school (TT4G78E) | 69.25% | 69.31% | 1,084 of 2,897 |
| Both | 69.02% | 69.40% | 858 of 2,897 |

Exact accuracy requires the same rating from 1 to 4. Detection counts a prediction of 1 or 2 for a teacher who reported either 1 or 2. The classifier with both questions made 27 more exact matches than the one adding enjoyment alone, but missed 226 more dissatisfied teachers. It also produced fewer false alarms (598 versus 859). Neither reliably identified dissatisfied individuals.

For the original regression task, adding both questions reduced RMSE from 0.590 to 0.526 and MAE from 0.512 to 0.401 before rounding. Adding enjoyment alone produced the highest rounded regression accuracy. Enjoyment and satisfaction are closely related opinions measured together, so this result does not establish future predictive ability or causation. The processed local data lack both questions.

## Reproduce the experiment

From the project root with the original dependencies, raw TALIS file and processed data present, run:

```sh
python3 -B experiments/extra_inputs/run.py
```

The script verifies the raw survey rows against the processed cohort. It fills missing answers with the most frequent training answer separately in each fold. Stress was missing for 142 training and 65 test responses. Enjoyment was missing for 318 training and 176 test responses.

Both random forests use the original hyperparameters, with squared error for regression and Gini impurity for classification. The classifier predicts the most probable rating. The regressor predicts a score that is rounded for exact matches. Five-fold validation holds out entire training systems. Both added questions together improved accuracy over the original inputs in all five folds for both models.

[Comparison](comparison.csv) contains international test results and unweighted mean fold accuracy. [Validation](folds.csv) contains individual folds. Accuracy, recall and precision are fractions. Blank precision means no low ratings were predicted. Regression errors use unrounded scores.

## Can these inputs reach 80%?

With these five encoded inputs, the test sample contains 191 distinct combinations. Even assigning each combination its most frequent **observed test rating** would match just 22,246 of 31,897 responses (69.74%). This retrospective bound applies only to this sample and encoding, assuming identical inputs receive identical predictions. Test answers were never used for fitting. To verify the bound separately, run from this folder:

```python
import run
train, test = run.load_responses()
fields = list(run.ITEMS)
filled = test.fillna(train[fields].mode().iloc[0])
counts = filled.groupby(run.BASE + fields).score.value_counts().unstack(fill_value=0)
print(len(counts), counts.max(axis=1).sum(), len(test))
```

## Binary classification and class weighting

[Notebook 04](../../notebooks/04_international_comparison.ipynb) runs all three stages. To repeat them separately from the project root, run the following commands.

```sh
python3 experiments/extra_inputs/run.py
python3 experiments/extra_inputs/binary.py
python3 experiments/extra_inputs/combined.py
```

The last stage tunes the weighted model on training folds. The [thresholds](weighted_thresholds.csv) show training results. The [test counts](weighted_test.csv) describe the reused international sample. See the [binary comparison](binary_results.md) for the baselines. The saved [model settings](../../models/international_binary.json) include full-precision cutoffs. The two added survey fields are ordinal values 1–4. Treat unavailable responses as missing values before applying the pipeline.
