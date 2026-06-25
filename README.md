# 📩 Spam Classification Engine

A Simple Spam Classification Engine that classifies a given SMS a spam or ham (not spam).

[Live Demo](https://arumparithi-spam-classification-app.streamlit.app)

---

## 🚀 Project Overview

This project builds a Spam Detection system using:

- Text preprocessing (NLTK)
- Feature extraction (Bag of Words)
- Gaussian Naive Bayes classifier
- Streamlit web interface for user interaction

The model takes user-entered sentences and predicts whether the message is **Spam** or **Not Spam**.

---

## 🛠️ Tech Stack

- Python
- Jupyter Notebook
- Pandas & Numpy
- Matplotlib  
- NLTK  
- Scikit-learn  
- Streamlit  
- Pickle  

---

## 🔍 How It Works

### 1️⃣ Data Preprocessing
- Remove punctuation  
- Remove stopwords using NLTK  
- Clean and tokenize text  

### 2️⃣ Feature Extraction
- Convert text into numerical vectors using **CountVectorizer (Bag of Words)**  

### 3️⃣ Model Training
- Train-Test Split  
- Gaussian Naive Bayes classifier  
- Evaluate using:
  - Confusion Matrix  
  - Classification Report  

### 4️⃣ Model Deployment
- Save trained model using Pickle  
- Build a simple web app using Streamlit  
- Users can input sentences and get predictions  

---

## 📊 Model Evaluation

The model is evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  

---

## ▶️ How to Run This Project
### Requirements
- [Dataset from Kaggle](https://www.kaggle.com/datasets/tmehul/spamcsv)
- Jupyter Notebook
- Python 3.x
- Pandas module (`pip install pandas`)
- Matplotlib module (`pip install matplotlib`)
- NLTK module (`pip install nltk`)
- Streamlit module (`pip install streamlit`)
### Run in Jupyter Notebook Terminal
```bash
streamlit run SpamApp.py
```

## Summary

This is for learning. Yet to be improved for better prediction by adding extra information.
