# Experiment 9 — News Article Multiclass Classification

**CNLP mini-project | Pranjal Seluriyal (5001222853) and Isha (500119683)**

## Dataset

News Classification Dataset 2026 (Kaggle): https://www.kaggle.com/datasets/mmumairkhattak/news-classification-dataset-2026-nlp-and-tc

Attach the dataset to the Kaggle notebook. The training notebook detects columns, cleans and deduplicates text, encodes class labels and performs a stratified 70/15/15 split. The final evaluation uses **3,600 held-out test articles**.

## Models and preprocessing

* TF-IDF features with Logistic Regression
* TF-IDF features with Linear SVM
* DistilBERT tokenization and fine-tuning

The original notebook includes preprocessing, model training, evaluation, confusion matrices, and exports.

## Results

|Model|Accuracy|Macro-F1|
|-|-:|-:|
|TF-IDF + Logistic Regression|90.06%|90.04%|
|TF-IDF + Linear SVM|90.39%|90.37%|
|DistilBERT|**93.08%**|**93.08%**|

See `results/model\_comparison.csv` and the figures for recorded results.

## Run

1. Open `experiment\_9.ipynb` in Kaggle with GPU and Internet enabled.
2. Attach the linked news dataset under Kaggle **Add Input**.
3. Run the notebook from the first cell in a fresh session. If dependencies are installed, restart the kernel as instructed before importing them.
4. Inspect detected dataset columns and label counts before training.
5. Run evaluation and export cells to reproduce comparison tables and figures.

## Saved artifacts

* `models/`: fitted TF-IDF + sklearn classifiers (`joblib`). Load only from trusted sources.
* `results/`: confusion matrices, class distribution, training loss and model comparison.

**Important:** The exported `distilbert\_final` folder in the supplied archive contains tokenizer/config files but **no model weight file** (`model.safetensors` or `pytorch\_model.bin`). The DistilBERT model cannot be reloaded from this repository until its weights are exported from the original Kaggle run. Do not claim this repo contains a runnable DistilBERT checkpoint.

Do not upload the Kaggle cache, installed sklearn package directory, or large raw datasets. Dataset license and redistribution permissions should be checked before rehosting data.

