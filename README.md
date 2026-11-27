# Sepsis prediction from early ICU histories

Using measurements from ICU hours 1–12, predict whether `SepsisLabel = 1` at any hour during hours 13–24. Hours are defined by `ICULOS`.

## Setup and reproduction

Run the commands below from the project root. The repository should contain `prepare_data.py`, `test_temporal_leakage.py`, `evaluate_best_models.py`, `training_demo.ipynb` and `requirements.txt`.

### 1. Create the environment and install dependencies

The reported results used Python 3.11.5. Use Python 3.11 and install the pinned dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Download training set A

The AWS CLI is included in `requirements.txt`. Download the public dataset without AWS credentials:

```bash
aws s3 sync --no-sign-request \
  s3://physionet-open/challenge-2019/1.0.0/training/training_setA/ \
  training_setA/
```

The patient `.psv` files will be saved in `training_setA/`.

### 3. Run preprocessing and the leakage tests

```bash
python prepare_data.py --data-dir training_setA --output-dir prepared_data
python -m unittest -v test_temporal_leakage.py
```

The feature matrix is written to `prepared_data/patient_features.csv`, with one row per patient containing predictors and the target. Cohort counts are printed to the console. The leakage tests use synthetic records and do not require the downloaded dataset; they can also be run separately before preprocessing.

### 4. Reproduce final model training and test evaluation

```bash
python evaluate_best_models.py \
  --data prepared_data/patient_features.csv \
  --output-dir test_results \
  --bootstrap 2000 \
  --seed 42
```

The script uses the fixed configurations selected in `training_demo.ipynb`. It fits them on the full training/validation set and evaluates the held-out test patients. It recreates the Notebook's stratified 80/20 split with `random_state=42`; the input CSV and row order must remain unchanged to reproduce the same patient partition. Parameter searches are not repeated.

Results are saved in `test_results/`, including:

- `test_results.csv` and `test_results.md`: test metrics and 95% confidence intervals.
- `calibration.png` and `calibration_bins.csv`: calibration plot and bin counts.
- `test_predictions.csv`: patient-level targets and predicted probabilities.
- `fitted_models.joblib`: fitted model pipelines and their feature lists.
- `patient_split.csv` and `evaluation_metadata.json`: split membership and reproducibility metadata.

### 5. Optional: rerun the Notebook experiments

To reproduce the development experiments, feature comparisons and five-fold cross-validation outputs, execute the Notebook after the steps above. This reruns the parameter searches and additional experiments, so it takes longer than the final evaluation script. Notebook dependencies are included in `requirements.txt`.

```bash
python -m ipykernel install --prefix .venv --name sepsis-project --display-name "Python (sepsis-project)"
python -m jupyter nbconvert --to notebook --execute training_demo.ipynb \
  --output training_demo.executed.ipynb \
  --ExecutePreprocessor.kernel_name=sepsis-project \
  --ExecutePreprocessor.timeout=-1
```

The output is `training_demo.executed.ipynb`. The held-out test results reported below correspond to the fixed configurations used in step 4.

## Part 1: Understanding and representing the EHR histories
### 1.1 Data exploration

#### Cohort construction

We defined hours using ICULOS rather than row position.

| Step | Patients remaining | Positive targets |
|---|-------------------:|---:|
| Initial dataset |              20336 | 541 |
| Exclude patients already label-positive during hours 1–12 |              19762 | 250 |
| Exclude negative candidates with missing outcome hours |             16,273 | 250 |
| Require at least 24 hourly records |             15,813 | 175 |

#### Class balance

The final cohort contained 15,813 patients:
175 positive patients (1.11%) and 15,638 negative patients (98.89%).

This substantial class imbalance makes accuracy alone insufficient
for evaluating the prediction models.

#### Measurement frequency and missingness

Patient histories were reindexed to ICU hours 1–12, with missing
hourly records filled with NaN. Missingness was calculated over
the full 12-hour window.

HR, MAP, Resp, O2Sat, and SBP were recorded most frequently,
averaging 9.43–10.11 observed hours per patient. All laboratory
variables had more than 80% missing values. The table below
summarizes availability and missingness for each variable.

| Variable | Mean observed hours per patient (out of 12) | Missing (%) |
|---|---:|---:|
| EtCO2 | 0.00 | 100.00 |
| Bilirubin_direct | 0.02 | 99.81 |
| TroponinI | 0.02 | 99.79 |
| Fibrinogen | 0.14 | 98.80 |
| Bilirubin_total | 0.20 | 98.30 |
| Alkalinephos | 0.25 | 97.95 |
| AST | 0.25 | 97.90 |
| Lactate | 0.65 | 94.59 |
| Calcium | 0.71 | 94.09 |
| Phosphate | 0.71 | 94.08 |
| PTT | 0.80 | 93.33 |
| SaO2 | 0.83 | 93.12 |
| Creatinine | 0.95 | 92.06 |
| Platelets | 0.98 | 91.83 |
| Magnesium | 1.06 | 91.20 |
| WBC | 1.10 | 90.85 |
| HCO3 | 1.17 | 90.27 |
| BUN | 1.18 | 90.20 |
| Chloride | 1.21 | 89.92 |
| Hgb | 1.33 | 88.96 |
| PaCO2 | 1.54 | 87.17 |
| Potassium | 1.59 | 86.76 |
| Hct | 1.80 | 85.04 |
| BaseExcess | 1.83 | 84.78 |
| Glucose | 1.87 | 84.44 |
| pH | 1.92 | 84.03 |
| FiO2 | 2.10 | 82.54 |
| Temp | 4.06 | 66.17 |
| DBP | 5.48 | 54.33 |
| Unit2 | 5.69 | 52.56 |
| Unit1 | 5.69 | 52.56 |
| SBP | 9.43 | 21.41 |
| O2Sat | 9.78 | 18.52 |
| Resp | 9.89 | 17.54 |
| MAP | 9.91 | 17.42 |
| HR | 10.11 | 15.77 |
| Gender | 11.20 | 6.67 |
| Age | 11.20 | 6.67 |
| HospAdmTime | 11.20 | 6.67 |

#### Modeling challenges

The main challenges are class imbalance and sparse laboratory data.
All 26 laboratory variables have more than 80% missing values within
the first 12 hours. Missing hourly records and differences in measurement
frequency make it difficult to construct consistent 
patient representations.
The small number of positive patients also limits the precision of
model evaluation.


### 1.2 Patient representation

I summarized each dynamic variable (vital signs and laboratory measurements) using its last observed value, mean, and range within hours 1–12, using available observations. Range was calculated only when at least two values were available; otherwise, it remained NaN.

Observation counts captured the number of hours with recorded values. The missingness indicator was set to 1 if a variable was completely missing during hours 1–12, and 0 if at least one value was observed. Measurement availability may indirectly reflect testing decisions, although a missing result does not necessarily mean that a test was not ordered.

This approach provides a compact, fixed-length representation for patient-level prediction using information available by hour 12, even when some information is missing. Remaining NaN values are handled separately according to each model’s requirements during preprocessing and training.

### 1.3 Temporal leakage check

Feature construction explicitly selects ICULOS 1–12. Automated tests verify
that changing all values after hour 12, or deleting all rows after hour 12,
leaves the feature vector unchanged. A further test runs the full preprocessing
pipeline twice and verifies that changing future predictor values leaves the
final representation unchanged.

## Part 2: Clinical outcome prediction

### Training and validation

The final cohort contained 15,813 patients, including 175 positives (1.11%). A stratified patient-level split reserved 20% for testing: 12,650 patients (140 positives) for training/validation and 3,163 patients (35 positives) for testing. Five-fold stratified cross-validation on the training/validation set was used to compare feature groups and model settings, using average precision (AP) as the primary selection metric. The split and cross-validation used `random_state=42`.

The reference baseline was logistic regression using the mean HR, SBP, temperature, respiratory rate and oxygen saturation during hours 1–12, with missingness indicators. This provides a simple reference using five vital signs. Additional models were logistic regression (LR), random forest (RF), histogram gradient boosting (GB) and a multilayer perceptron (MLP).

All imputers and scalers were fitted within each cross-validation training fold. Feature groups and hyperparameters were selected using validation results. The selected configurations were then fitted on the full training/validation set before evaluating the held-out test set. RF was retained as the primary model based on validation results; all model comparisons are reported below.

### Class imbalance and missing values

Stratification preserved the positive proportion across splits and folds. Positive-class weighting was tested for LR, RF and GB, but did not improve validation AP and increased the Brier score, so unweighted models were retained. No over- or undersampling was used. PR-AUC and AP were reported alongside ROC-AUC to assess performance with rare positives.

LR and MLP used median imputation followed by standardization, both fitted on training patients only. Features completely missing in a training partition were retained and filled with zero. The baseline additionally used missingness indicators. RF and GB used native NaN handling without imputation or scaling. The full representation included observation counts and indicators of complete missingness; RF used value summaries and background features.

### Five-fold cross-validation

Results are reported as mean ± sample standard deviation across five
validation folds. SD describes variability between folds and is not
a 95% confidence interval. These folds were also used for model selection.

| Model | ROC-AUC (mean ± SD) | PR-AUC (mean ± SD) | AP (mean ± SD) | Brier (mean ± SD) |
|---|---:|---:|---:|---:|
| Baseline | 0.635092 ± 0.039955 | 0.037737 ± 0.017410 | 0.044193 ± 0.016925 | 0.010871 ± 0.000037 |
| LR | 0.676624 ± 0.022456 | 0.038094 ± 0.018354 | 0.044321 ± 0.017838 | 0.010914 ± 0.000006 |
| RF | 0.717968 ± 0.035447 | 0.037030 ± 0.009361 | 0.044345 ± 0.011299 | 0.010855 ± 0.000029 |
| GB | 0.703250 ± 0.011639 | 0.036106 ± 0.021306 | 0.040654 ± 0.022007 | 0.010874 ± 0.000030 |
| MLP | 0.689271 ± 0.033868 | 0.028103 ± 0.005905 | 0.033035 ± 0.007357 | 0.010888 ± 0.000024 |

### Held-out test results

Results are reported with 95% percentile confidence intervals from
2,000 stratified patient bootstrap resamples. The intervals condition
on the fitted models and observed class counts; they exclude training
variability and uncertainty in prevalence.

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | AP (95% CI) | Brier (95% CI) |
|---|---:|---:|---:|---:|
| Baseline | 0.686116 (0.587825–0.777257) | 0.038085 (0.018481–0.080973) | 0.042744 (0.021697–0.097957) | 0.010818 (0.010652–0.010972) |
| LR | 0.686865 (0.599995–0.770862) | 0.033573 (0.016939–0.069776) | 0.037771 (0.019572–0.089387) | 0.010900 (0.010870–0.010929) |
| RF | 0.721785 (0.635559–0.805755) | 0.045324 (0.022447–0.096934) | 0.052091 (0.026128–0.121731) | 0.010801 (0.010697–0.010902) |
| GB | 0.696282 (0.609402–0.781096) | 0.066051 (0.019063–0.149842) | 0.069806 (0.022227–0.158562) | 0.010826 (0.010715–0.010931) |
| MLP | 0.716898 (0.630505–0.796658) | 0.067433 (0.020426–0.151778) | 0.071134 (0.023726–0.160322) | 0.010796 (0.010660–0.010920) |

PR-AUC uses trapezoidal integration of the precision–recall curve.
AP is calculated separately using average_precision_score.
Higher ROC-AUC, PR-AUC and AP are better; lower Brier scores are better.

### Interpretation

**Does the model separate higher-risk from lower-risk patients better than the baseline?** RF had higher test ROC-AUC (0.7218 vs 0.6861) and PR-AUC (0.0453 vs 0.0381), suggesting improved risk separation. MLP and GB had the highest test PR-AUC point estimates. However, only 35 test patients were positive, and the confidence intervals were wide. These results suggest improvement but provide limited evidence about the size and consistency of differences between models. The test results were not used to revise the selected configurations.

**Can predicted probabilities be read as reliable risk estimates?** Their reliability remains uncertain. Brier scores were approximately 0.0108–0.0109, compared with 0.010943 for a constant predictor using the training prevalence. The improvement was small. The calibration plot showed deviations from the diagonal, and the limited number of positive outcomes makes the grouped estimates uncertain. Further validation would be needed to establish reliable individual risk estimates.

![Held-out test calibration](calibration.png)

## Part 3: Evaluation and limitations

### 1. Why is a patient-level split necessary here?

Hourly records from the same patient are correlated and share background information. Splitting these records across training and testing would allow the model to encounter information from the same patient in both sets, causing data leakage and potentially overestimating model performance.

### 2. How does requiring 24 hours of records change the study population, and who is left out?

Requiring at least 24 hourly records retains patients with sufficiently long recorded ICU histories. However, some patients already had SepsisLabel = 1 during hours 13–24 but were excluded because they had fewer than 24 records, even though their positive outcome was already known. This further reduces the already small number of positive cases, making model training and evaluation more difficult. It also limits generalizability to patients with shorter available histories.

### 3. What are the weaknesses of the outcome definition?

PhysioNet shifts SepsisLabel six hours before clinical onset, so labels first becoming positive during hours 13–24 correspond approximately to onset during hours 19–30 [1]. Patients whose labels become positive after hour 24 are counted as negatives, even if they later develop sepsis. This limits the target to events within a fixed window. Using only hours 1–12 may also miss important changes during hours 13–14 before a label becomes positive at hour 15, making the event harder to predict.

### 4. What would change if the model were evaluated in a different hospital?

With few positive cases, the current performance estimates already have considerable uncertainty. Differences in patient populations, measurement frequency, missingness patterns and documentation practices at another hospital could further affect model performance and calibration. The current results may therefore not generalize to other hospitals, making external validation necessary.

### 5. What would need to change in the evaluation before a prospective clinical deployment?

Before clinical deployment, the model should be tested on new patient populations and in different hospitals to assess generalizability. Its intended users, patient population and conditions of use should be clearly defined. A silent pilot could first compare predictions with actual outcomes without influencing care. Subsequent clinical evaluation should assess how clinicians use the model, its clinical benefits and its safety [2].

### 6. Which problems would also arise for biologic treatment outcomes in IBD, and what would differ?

Shared challenges include irregular measurements, missing data, limited labelled outcomes, patient-level leakage and differences between hospitals. IBD treatment response prediction typically involves longer follow-up, making loss to follow-up an additional concern. Missing follow-up should not automatically be treated as treatment failure. If the model is used to rank treatments, confounding must also be addressed, since predicting an observed response does not establish which treatment would work best [3].

## References

1. [PhysioNet/Computing in Cardiology Challenge 2019: data and label definitions](https://physionet.org/content/challenge-2019/1.0.0/).
2. Vasey et al. (2022). [Reporting guideline for the early stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116198/).
3. Hernán and Robins (2016). [Using Big Data to Emulate a Target Trial When a Randomized Trial Is Not Available](https://pmc.ncbi.nlm.nih.gov/articles/PMC4832051/).
