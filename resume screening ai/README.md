# AI Resume Screening System

A beginner-friendly AI/ML project that classifies resume text into job categories using NLP and machine learning.

## Features
- Clean and preprocess resume text
- Convert text into numerical features using TF-IDF
- Train a Logistic Regression model
- Evaluate accuracy
- Save trained model and vectorizer
- Run a Streamlit web app for real-time prediction

## Job Categories
- AI/ML Intern
- Data Science
- Web Developer
- QA Tester
- HR
- Marketing

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
resume-screening-ai/
├── app.py
├── train_model.py
├── dataset.csv
├── requirements.txt
├── README.md
└── models/
    ├── resume_model.pkl
    └── tfidf_vectorizer.pkl
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Run the app
```bash
streamlit run app.py
```

## Example Resume Text

```text
Python machine learning pandas numpy scikit-learn data analysis model training artificial intelligence deep learning
```

## CV Description

**AI Resume Screening System**  
Built an AI/ML-based resume screening system using Python, NLP, and Scikit-learn to classify resumes into job categories. Applied text preprocessing, TF-IDF feature extraction, Logistic Regression model training, evaluation, and deployed a simple Streamlit app for real-time predictions.

## Future Improvements
- Add PDF resume upload
- Use a larger real-world dataset
- Add confidence score visualization
- Improve model using advanced NLP models
