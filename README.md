# Diabetes Classification using Scikit-learn, Git and DVC

## Dataset
Synthetic diabetes dataset: 5000 rows, 15 features, target column = `diabetes`
(3230 samples of class 1 and 1770 of class 0, so the data is imbalanced).

## Project structure
```
data/raw/diabetes.csv        original dataset (DVC tracked)
data/processed/              all processed dataset versions (DVC tracked)
models/                      trained models (DVC tracked)
results/comparison.csv       model comparison table
src/preprocess.py            preprocessing script
src/train.py                 training and evaluation script
notebooks/analysis.ipynb     notebook version of the workflow
```

## Workflow
1. Stratified 80/20 train-test split (`random_state=42`): 4000 train, 1000 test
2. Min-Max scaling with Scikit-learn (scaler fitted on train only, then applied to test to avoid data leakage)
3. SMOTE applied to the training set only (train balanced to 2584 / 2584). The test set is never resampled.
4. Every processed version is saved in `data/processed/` and tracked with DVC:
   - `train_split.csv`, `test_split.csv` (raw split)
   - `train_scaled.csv`, `test_scaled.csv` (scaled)
   - `train_smote.csv` (scaled + SMOTE)
   - `minmax_scaler.pkl`
5. Three classifiers trained on `train_smote.csv`: Logistic Regression, Random Forest, KNN
6. Each model evaluated on the original, untouched (scaled, not resampled) test set
7. Models saved in `models/` and tracked with DVC

## How to run
```
pip install -r requirements.txt
dvc pull            # downloads data and models from the DVC remote
python src/preprocess.py
python src/train.py
```

## Model evaluation results (test set, 1000 samples)

| Model               | Accuracy | Precision | Recall |
|:--------------------|---------:|----------:|-------:|
| Logistic Regression |   0.9600 |    0.9856 | 0.9520 |
| Random Forest       |   1.0000 |    1.0000 | 1.0000 |
| KNN                 |   0.9010 |    0.9566 | 0.8870 |

## Conclusion
Random Forest scored best on all three metrics, followed by Logistic Regression, then KNN.
A perfect score is possible here because the dataset is synthetic and features such as
`hba1c` and `fasting_glucose` separate the classes very clearly; real-world medical data
would normally give lower scores.

## DVC tracking
Tracked with DVC: `data/raw/diabetes.csv`, `data/processed`, `models`.
The `.dvc` files are committed to Git; the actual data lives in the DVC remote.
