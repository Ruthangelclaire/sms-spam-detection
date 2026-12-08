# Intelligent SMS Spam Detection System
Tech4Youth ML/AI Engineering Track — Capstone Project 4 (NLP and supervised learning).

Classifies SMS messages as spam or ham using TF-IDF and a trained Linear SVM. Includes an interactive Streamlit application, dataset overview and model evaluation.

**Live dashboard:** Add your Streamlit URL after deployment.

## Run locally
Use Python 3.12 or 3.13.
```bash
pip install -r requirements.txt
streamlit run app.py
```
## Retrain
```bash
python train.py
```
## Deploy
Upload the contents of this folder to a GitHub repository. At https://share.streamlit.io/ create an app, select your repository and main branch, set the main file path to `app.py`, and select Python 3.12 or 3.13 in advanced settings. Deploy. No secrets are required.

## Results
The supplied `spam.csv` contains 5,572 rows; 5,157 remain after cleaning. Three models were compared on validation data. Linear SVM was selected by spam F1 and achieved 98.84% accuracy and 95.16% spam F1 on a separate test set.

## Files
- `app.py`: Streamlit interface
- `train.py`: reproducible training and evaluation
- `sms_spam_detection.ipynb`: analysis notebook
- `data/spam.csv`: supplied dataset
- `models/`: trained TF-IDF and classifier pipeline
- `reports/`: report, metrics, plots and error analysis

See [project report](reports/REPORT.md). Dataset provenance was not supplied; confirm attribution and redistribution permission before publishing. Predictions are not guarantees of message safety.
