# Development of an Intelligent SMS Spam Detection System Using Natural Language Processing and Machine Learning
Tech4Youth ML/AI Engineering Track — Capstone Project

## Abstract
This project classifies SMS messages into spam and legitimate (ham) categories using supervised machine learning. Three classifiers were compared using TF-IDF features. Linear SVM achieved the highest validation spam F1 and was evaluated on an independent test set, achieving 98.84% accuracy and 95.16% spam F1. A Streamlit interface enables interactive classification and exploration of results.

## Problem and objectives
Unwanted SMS messages waste time and may expose recipients to fraud. Manual filtering is impractical at scale. The objectives are to clean labelled text, extract TF-IDF features, compare classifiers, evaluate errors and provide an interactive prediction interface.

## Dataset and preprocessing
The supplied SMS classsification_2.zip contains spam.csv with 5,572 rows (4,825 ham and 747 spam). It was selected instead of the combined dataset because the latter contains very long texts and potentially synthetic examples. The exact original source and licence were not provided. Only v1 and v2 were used, renamed label and text; unused columns were excluded. Blank texts, invalid labels, conflicting labels and duplicate normalized texts were removed. The final dataset contains 5,157 messages: 4,515 ham and 642 spam. Lowercasing, accent normalization and word tokenization are performed by the vectorizer. Unigrams and bigrams with minimum document frequency 2 are weighted by TF-IDF with sublinear term frequency. No separate stop-word removal was applied, to retain useful context.

## Methodology
Stratified splitting with seed 42 produced 3,093 training, 1,032 validation and 1,032 test examples. Each model used a pipeline fitted only on training data, avoiding TF-IDF leakage. Multinomial Naive Bayes, balanced Logistic Regression and balanced Linear SVM were compared on validation data. The best model was selected by spam F1, refitted on training plus validation data, then evaluated on the untouched test set.

## Results
| Validation model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| Naive Bayes | 96.32% | 100% | 70.54% | 82.73% |
| Logistic Regression | 98.64% | 93.23% | 96.12% | 94.66% |
| Linear SVM | 98.93% | 96.83% | 94.57% | 95.69% |

![Comparison](model_comparison.png)

Final test accuracy: 98.84%; spam precision: 98.33%; recall: 92.19%; F1: 95.16%. Confusion matrix: 902 true negatives, 2 false positives, 10 false negatives and 118 true positives.

![Confusion matrix](confusion_matrix.png)

## Error analysis
Some spam messages resemble personal conversations or service notifications, leading to missed spam. One legitimate technical message about Linux intrusion detection was incorrectly flagged. These errors show the limitations of lexical features. Future work could use character n-grams, newer datasets and threshold tuning with independent validation. Full error examples are in errors.csv.

## Application and limitations
The Streamlit application has a message classifier, dataset overview and model performance page. The saved pipeline applies identical preprocessing at inference. The dataset is imbalanced, its provenance is unverified, and near-duplicate templates may remain across splits. Results do not establish real-world performance on modern or multilingual spam. The SVM outputs a class, not a calibrated probability. Deployment and public access must be verified by the user.

## Conclusion
TF-IDF and Linear SVM provide a practical baseline for SMS spam classification. The project demonstrates preprocessing, model comparison, evaluation and application integration.

## References
- Supplied SMS classification dataset (original provenance not provided).
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Streamlit documentation: https://docs.streamlit.io/
