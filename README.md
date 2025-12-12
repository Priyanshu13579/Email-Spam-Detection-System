# Email Spam Detection

A simple machine learning project that classifies SMS/email messages as spam or ham (not spam). It includes data exploration, text cleaning, feature extraction with TF-IDF, and multiple models (Naive Bayes, Logistic Regression, SVM) with accuracy comparison and visualizations.

## Features
- Dataset loading and basic EDA (shape, columns, missing values)
- Visualizations:
  - Spam vs Ham distribution (bar chart)
  - Word clouds for spam and ham messages
- Text preprocessing:
  - Lowercasing, URL/HTML removal, numbers/punctuation cleanup
  - Stopword removal and lemmatization (NLTK)
- TF-IDF feature extraction
- Models:
  - Multinomial Naive Bayes
  - Logistic Regression
  - Linear SVM
- Evaluation:
  - Accuracy, classification report, confusion matrices
- Simple function to predict spam/ham for custom messages

## Project Structure
```
Email Spam Detection/
├─ dataset/
│  └─ spam_ham_dataset.csv
├─ main.py
└─ README.md
```

## Requirements
- Python 3.9+ (Windows)
- Packages:
  - pandas, matplotlib, seaborn
  - scikit-learn
  - wordcloud
  - nltk

## Installation (Windows, VS Code Terminal)
```
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip
python -m pip install pandas matplotlib seaborn scikit-learn wordcloud nltk
```

First time NLTK use (downloads required data):
```
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

## Usage
1. Place `spam_ham_dataset.csv` in `dataset/`.
2. Run the project:
```
python main.py
```
3. View printed metrics and plots in the output window and pop-up charts.

## Notes
- If VS Code shows “Import could not be resolved” for `nltk` or others, ensure the correct interpreter is selected and the packages are installed in that environment.
- You can tweak TF-IDF `max_features` and model parameters in `main.py` to experiment.

## License
This project is for educational purposes. Add a license if you plan to share or reuse.
