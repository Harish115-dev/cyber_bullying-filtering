# 🛡️ Cyberbullying Detection Using Machine Learning

A Natural Language Processing (NLP) project that detects cyberbullying content from social media text using Machine Learning techniques. The project applies text preprocessing, TF-IDF vectorization, class imbalance handling with SMOTE, and multiple classification algorithms to identify cyberbullying messages.

---

## 📌 Project Overview

Cyberbullying has become a significant issue on online platforms and social media. Detecting harmful content automatically can help create safer digital communities.

This project builds a machine learning pipeline to classify text as:

* **No** → Non-cyberbullying content
* **Yes** → Cyberbullying content

The dataset is preprocessed using NLP techniques and transformed into numerical features using TF-IDF before training multiple machine learning models.

---

## 🚀 Features

* Data Cleaning and Preprocessing
* Duplicate Removal
* Text Normalization
* Stopword Removal
* Stemming using Porter Stemmer
* TF-IDF Vectorization with Unigrams and Bigrams
* Handling Class Imbalance using SMOTE
* Multiple Machine Learning Models
* Hyperparameter Tuning using GridSearchCV
* ROC-AUC Evaluation
* Confusion Matrix Visualization
* Model Interpretability using Feature Coefficients

---

## 📂 Dataset

**Dataset:** Formspring Cyberbullying Dataset

Target Classes:

| Label | Meaning           |
| ----- | ----------------- |
| No    | Non-Cyberbullying |
| Yes   | Cyberbullying     |

---

## 🔧 Data Preprocessing

The following preprocessing steps were applied:

1. Convert text to lowercase
2. Remove special characters and numbers
3. Tokenization
4. Stopword removal
5. Porter Stemming
6. TF-IDF feature extraction

TF-IDF Configuration:

```python
TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)
```

---

## ⚖️ Handling Class Imbalance

The dataset contained significantly fewer cyberbullying samples than non-cyberbullying samples.

To address this issue:

* SMOTE (Synthetic Minority Oversampling Technique) was applied
* Integrated inside a Pipeline to avoid data leakage during cross-validation

---

## 🤖 Models Evaluated

The following machine learning models were compared:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Random Forest Classifier
4. Linear Support Vector Machine (SVM)

---

## 🏆 Best Model

### Logistic Regression

Hyperparameters selected using GridSearchCV:

```python
LogisticRegression(
    C=0.01,
    penalty='l2',
    solver='liblinear',
    class_weight='balanced',
    max_iter=1000
)
```

---

## 📊 Final Results

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 94%   |
| Precision | 54%   |
| Recall    | 62%   |
| F1-Score  | 0.58  |
| ROC-AUC   | 0.898 |

Classification Report:

```text
              precision    recall  f1-score

No              0.97      0.96      0.97
Yes             0.54      0.62      0.58
```

---

## 🔍 Model Interpretation

### Strong Cyberbullying Indicators

The model identified the following words as strong indicators of cyberbullying:

* bitch
* fuck
* fake
* hoe
* ass
* ugly
* stupid
* hate

### Strong Non-Cyberbullying Indicators

The model identified the following words as indicators of non-cyberbullying content:

* love
* good
* haha
* favorite
* person
* lol

This analysis improves model transparency and interpretability.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* Matplotlib

---

## 📈 Workflow

```text
Dataset
   ↓
Data Cleaning
   ↓
Text Preprocessing
   ↓
TF-IDF Vectorization
   ↓
Train-Test Split
   ↓
SMOTE
   ↓
Model Training
   ↓
GridSearchCV
   ↓
Evaluation
   ↓
Final Model
```

---

## 💾 Model Saving

The trained model and vectorizer can be saved using:

```python
joblib.dump(best_model, "cyberbullying_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
```

---

## 🎯 Future Improvements

* Deep Learning (LSTM, GRU)
* Transformer Models (BERT, RoBERTa)
* Real-Time Web Application
* Multi-Class Cyberbullying Detection
* Explainable AI Integration

---

## 👨‍💻 Author

**Harish Rathwa**

Machine Learning & Data Science Enthusiast

If you found this project useful, consider giving it a ⭐ on GitHub.
