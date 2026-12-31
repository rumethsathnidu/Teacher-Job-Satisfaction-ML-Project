# Identifying teachers who reported low satisfaction

Among 31,897 international test respondents, 2,897 (9.08%) rated job satisfaction 1 or 2. The other 29,000 rated it 3 or 4. Always predicting the larger group achieves 90.92% accuracy and misses everyone with low satisfaction. This follow-up therefore evaluates recall (the share of low ratings detected) and precision (the share of flags that were correct). F1 is their harmonic mean.

## International test results

| Approach | Detected | Missed | False alarms | Recall | Precision | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flag anyone who would choose another career | 2,098 | 799 | 4,828 | 72.42% | 30.29% | 42.72% | 82.36% |
| Three inputs, balanced weights | 2,098 | 799 | 4,828 | 72.42% | 30.29% | 42.72% | 82.36% |
| Three inputs, threshold 0.271 | 2,098 | 799 | 4,828 | 72.42% | 30.29% | 42.72% | 82.36% |
| Five inputs, default threshold 0.500 | 915 | 1,982 | 655 | 31.58% | 58.28% | 40.97% | 91.73% |
| Five inputs, threshold 0.273 | 1,572 | 1,325 | 1,945 | 54.26% | 44.70% | 49.02% | 89.75% |
| Five inputs, threshold 0.170 | 1,993 | 904 | 3,804 | 68.80% | 34.38% | 45.85% | 85.24% |
| Five inputs, balanced weights | 2,352 | 545 | 5,796 | 81.19% | 28.87% | 42.59% | 80.12% |

The two adjusted three-input models flagged exactly the same 6,926 respondents as the career rule. With five inputs, balanced weights identified 254 more low ratings than the rule at the cost of 968 more false alarms. The five-input model tuned for F1 gave the highest F1 but missed 1,325 low ratings. Neither the rule nor these models can reliably determine an individual's satisfaction.

## Design and limitations

The target is a binary indicator of ratings 1–2. These accuracy figures cannot be compared directly with exact matches on the original four-point scale. This exploratory study reuses an international test set examined previously. It makes no claim of validation in Western Province.

The original inputs are experience band, school level and career preference. The [two extra questions](README.md) cover stress at work and enjoyment of working at the school. Enjoyment overlaps conceptually with job satisfaction and was measured at the same time. Neither extra item is in the processed local data.

Random forests used 100 trees, maximum depth 5, at least 150 responses per leaf, Gini impurity and seed 42. Training used 78,724 respondents from 42 education systems. Eleven separate systems supplied the test sample. Preprocessing was fitted inside each training fold. Balanced weights use inverse class frequencies and a cutoff of 0.5. For unweighted forests, five-fold validation grouped by education system produced out-of-fold training scores. One cutoff maximized low-class F1. The other maximized precision subject to at least the training career rule's recall (75.03%). That training target was not guaranteed in the test systems. Cutoffs above are rounded for display.

## Reproduce

Run `python3 -B experiments/extra_inputs/binary.py` from the project root with the [same data and dependencies](README.md). The script imports the cohort loader from `run.py`. See [test metrics and counts](binary_test.csv) and [training threshold selection](binary_thresholds.csv). Precision is left blank when no one was flagged.

## Combining weights and threshold tuning

For the five-input weighted model, the cutoff that maximised F1 on the training folds was 0.741. The international test yielded 1,572 true positives, 1,325 missed low ratings, 1,945 false alarms and 27,055 true negatives. Recall was 54.26%, precision was 44.70%, F1 was 49.02% and binary accuracy was 89.75%. The unweighted model with a cutoff of 0.273 gave the same counts. The weighting step added no observable benefit at these two tuned cutoffs. [Full comparison](weighted_test.csv).
