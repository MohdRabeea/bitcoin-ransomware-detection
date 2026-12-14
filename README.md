# Bitcoin Ransomware Detection

Binary classifier that flags Bitcoin addresses associated with known ransomware families, using the eight transaction-graph features from the BitcoinHeist dataset. Built as the course project for ITCE481 Applied Machine Learning at the University of Bahrain.

## Final model

A soft-voting blend of two XGBoost pipelines, so the project still uses a single classifier algorithm:

- **Model A, campaign:** a `TargetEncoder` on the exact payment amount plus 26 engineered features. Ransomware families tend to ask many victims for the same amount.
- **Model B, roundness:** 33 features that describe how round the amount is, since ransom demands are usually round numbers.

The blend is wrapped in `TunedThresholdClassifierCV`, which tunes the decision threshold for class-1 F1 on inner cross-validation folds. `GridSearchCV` tunes Model A's depth and learning rate and the blend weights on outer folds. Every fitted step lives inside the pipeline, and the 20% test set is used once at the end.

![Pipeline overview](figures/pipeline_overview.png)

## Results on the held-out test set

Test set: 4,000 rows, of which 200 are ransomware.

| Metric | Value |
|---|---|
| Accuracy | 0.9627 |
| Precision (class 1) | 0.6123 |
| Recall (class 1) | 0.6950 |
| F1 (class 1) | 0.6511 |
| Average precision | 0.7009 |
| Best CV F1 (training only) | 0.5854 |

![Confusion matrix](figures/confusion_matrix.png)

## Repository contents

| File | Description |
|---|---|
| `script.py` | Full training and evaluation script |
| `notebook.ipynb` | The same model, explained step by step, with outputs |
| `requirements.txt` | Pinned library versions |
| `bitcoinheist_20k_sample.csv` | The course dataset (see Data) |
| `figures/` | Pipeline diagrams and result plots |

## Data

`bitcoinheist_20k_sample.csv` is the reduced dataset provided by the course: a stratified 20,000-row sample of the BitcoinHeist dataset with 95% class 0 and 5% class 1. It has eight features (`year, day, length, weight, count, looped, neighbors, income`) and a binary `label`. The Bitcoin address column was removed.

The source data is the Bitcoin Heist Ransomware Address dataset by Akcora et al., from the UCI Machine Learning Repository (https://doi.org/10.24432/C5BG8V), and is licensed under CC BY 4.0.

## How to run

```bash
pip install -r requirements.txt
python script.py
```

The script prints the results and saves `confusion_matrix.png` and `threshold_curve.png`. Versions are pinned because other versions of scikit-learn and XGBoost gave slightly different CV scores.

## Limitations

- Class 0 means "not known to be ransomware", not "benign", so label noise caps precision.
- The required random train/test split mixes years, so time-based features may score better here than on future data.
- The Bitcoin address is not in the data, so rows from the same address can land in both training and test.
- The 5% positive rate comes from sampling. The full dataset has far fewer positives, so precision in practice would be lower.
- With only 200 test positives, the test F1 has an uncertainty of roughly ±0.03.

## References

- C. G. Akcora, Y. Li, Y. R. Gel and M. Kantarcioglu, "BitcoinHeist: Topological Data Analysis for Ransomware Detection on the Bitcoin Blockchain," IJCAI-PRICAI 2020.
- M. Alsaif, "Machine Learning-Based Ransomware Classification of Bitcoin Transactions," Applied Computational Intelligence and Soft Computing, 2023.
- T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," PLOS ONE, 2015.

## Authors

Mohammed Rabeea and Mohamed Fadhel