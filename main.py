# ============================================================================
# IMPORT REQUIRED LIBRARIES
# ============================================================================

# Import pandas library for working with data tables/spreadsheets
import pandas as pd
# Import matplotlib library for creating charts and graphs
import matplotlib.pyplot as plt
# Import seaborn library for better-looking statistical visualizations
import seaborn as sns
# Import WordCloud library for creating word clouds (visual representations of text)
from wordcloud import WordCloud

# ============================================================================
# STEP 1: Data Loading and Exploration (Understanding the dataset)
# ============================================================================

# Read the CSV file (spreadsheet) and store it in variable 'df' (dataframe)
df = pd.read_csv("dataset/spam_ham_dataset.csv")
# Print the first 5 rows of the dataset to see what data looks like
print(df.head())
# Print the number of rows and columns (shape) in the dataset
print(df.shape)     # rows, columns
# Print all the column names in the dataset
print(df.columns)   # column names
# Print information about data types and missing values
print(df.info())           # datatypes + missing values
# Print summary statistics (mean, min, max, etc.) for all columns
print(df.describe(include='all'))  # stats for text columns

# Check if there are any empty/missing values in the dataset
print(df.isnull().sum())
# Remove rows that have empty/missing values
df = df.dropna()

# Remove the unnecessary column named "Unnamed: 0"
df = df.drop(columns=["Unnamed: 0"])
# Print the first 5 rows again to confirm the data looks good
print(df.head())

# ============================================================================
# VISUALIZATION 1: Bar chart showing count of Spam vs Ham messages
# ============================================================================

# Create a bar chart showing how many spam and ham messages are in the dataset
sns.countplot(x=df["label"])
# Add a title to the chart
plt.title("Spam vs Ham Distribution")
# Display the chart on screen
plt.show()

# ============================================================================
# VISUALIZATION 2: Word Cloud for Spam messages
# ============================================================================

# Import WordCloud again (already imported above, but good to be explicit)
from wordcloud import WordCloud

# Combine all spam messages into one big string (spam has label_num = 1)
spam_text = " ".join(df[df["label_num"] == 1]["text"])
# Create a word cloud from spam text with width=800 pixels, height=400, black background
wc_spam = WordCloud(width=800, height=400, background_color="black").generate(spam_text)

# Display the word cloud image
plt.imshow(wc_spam)
# Turn off the axis labels and numbers
plt.axis("off")
# Add title to the word cloud
plt.title("Spam WordCloud")
# Show the word cloud
plt.show()

# ============================================================================
# VISUALIZATION 3: Word Cloud for Ham (legitimate) messages
# ============================================================================

# Combine all ham messages into one big string (ham has label_num = 0)
ham_text = " ".join(df[df["label_num"] == 0]["text"])
# Create a word cloud from ham text with white background
wc_ham = WordCloud(width=800, height=400, background_color="white").generate(ham_text)

# Display the ham word cloud image
plt.imshow(wc_ham)
# Turn off the axis labels and numbers
plt.axis("off")
# Add title to the word cloud
plt.title("Ham WordCloud")
# Show the word cloud
plt.show()

# ============================================================================
# STEP 2: Text Preprocessing (Cleaning the text data)
# ============================================================================

# Import nltk library for natural language processing
import nltk
# Import regular expressions library for pattern matching and text cleaning
import re
# Import stopwords (common words like 'the', 'is', 'a' that don't add meaning)
from nltk.corpus import stopwords
# Import WordNetLemmatizer for converting words to their base form
from nltk.stem import WordNetLemmatizer

# Download stopwords dataset from internet (run this once)
nltk.download('stopwords')
# Download wordnet dataset from internet (run this once)
nltk.download('wordnet')

# Create a set of English stopwords (words to remove)
stop_words = set(stopwords.words('english'))
# Create a lemmatizer object for converting words to base form
lemm = WordNetLemmatizer()

# Define a function to clean text
def clean_text(text):
    # Convert all letters to lowercase (so "Hello" and "hello" are treated the same)
    text = text.lower()
    
    # Remove URLs (web addresses) from text using regex pattern
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove HTML tags (like <br>, <p>, etc.) from text
    text = re.sub(r'<.*?>', '', text)
    
    # Remove all numbers from text
    text = re.sub(r'\d+', '', text)
    
    # Remove punctuation and special characters, keep only letters and spaces
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    
    # Remove extra spaces (replace multiple spaces with single space) and trim edges
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords and convert words to their base form (lemmatization)
    text = " ".join(
        lemm.lemmatize(word) for word in text.split()
        if word not in stop_words
    )
    
    # Return the cleaned text
    return text

# Apply the clean_text function to every message in the dataset
df["clean_text"] = df["text"].apply(clean_text)
# Print first 5 rows showing original text vs cleaned text for comparison
print(df[["text", "clean_text"]].head())
# Print first 5 cleaned text messages
print(df["clean_text"].head())

# Print the first cleaned message to see it clearly
print(df["clean_text"].iloc[0])

# ============================================================================
# STEP 3: Feature Extraction using TF-IDF
# ============================================================================

# Import function to split data into training and testing sets
from sklearn.model_selection import train_test_split
# Import TfidfVectorizer to convert text into numerical features
from sklearn.feature_extraction.text import TfidfVectorizer

# Store cleaned text messages in variable X (features/input)
X = df["clean_text"]          # cleaned text
# Store labels (0 for ham, 1 for spam) in variable y (target/output)
y = df["label_num"]           # 1 = spam, 0 = ham

# Split data into 80% training and 20% testing
# X_train: 80% of text for training, X_test: 20% for testing
# y_train: 80% of labels for training, y_test: 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create a TF-IDF vectorizer that will convert text to numbers (max 5000 features)
tfidf = TfidfVectorizer(max_features=5000)

# Convert training text to TF-IDF numerical features (fit and transform)
X_train_tfidf = tfidf.fit_transform(X_train)
# Convert testing text to TF-IDF numerical features (only transform)
X_test_tfidf = tfidf.transform(X_test)

# Print the size/shape of training data after converting to numbers
print("TF-IDF Training Shape:", X_train_tfidf.shape)
# Print the size/shape of testing data after converting to numbers
print("TF-IDF Testing Shape:", X_test_tfidf.shape)

# ============================================================================
# STEP 4: Model Building using NAIVE BAYES CLASSIFIER
# ============================================================================

# Import Naive Bayes algorithm for classification
from sklearn.naive_bayes import MultinomialNB

# Create a Naive Bayes model object
nb_model = MultinomialNB()
# Train the Naive Bayes model using training data
nb_model.fit(X_train_tfidf, y_train)

# Make predictions on test data using the trained Naive Bayes model
nb_pred = nb_model.predict(X_test_tfidf)

# Import accuracy metric to measure model performance
from sklearn.metrics import accuracy_score

# Print how accurate the Naive Bayes model is (0 to 1 or 0% to 100%)
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))

# ============================================================================
# STEP 5: Model Building using LOGISTIC REGRESSION
# ============================================================================

# Import Logistic Regression algorithm for classification
from sklearn.linear_model import LogisticRegression

# Create a Logistic Regression model (max_iter=1000 is max iterations)
log_model = LogisticRegression(max_iter=1000)
# Train the Logistic Regression model using training data
log_model.fit(X_train_tfidf, y_train)

# Make predictions on test data using the trained Logistic Regression model
log_pred = log_model.predict(X_test_tfidf)
# Make predictions again (this line is repeated, can be removed)
log_pred = log_model.predict(X_test_tfidf)

# Print how accurate the Logistic Regression model is
print("Logistic Regression Accuracy:", accuracy_score(y_test, log_pred))

# ============================================================================
# STEP 6: Model Building using SUPPORT VECTOR MACHINE (SVM)
# ============================================================================

# Import Support Vector Machine algorithm for classification
from sklearn.svm import LinearSVC

# Create a Support Vector Machine model object
svm_model = LinearSVC()
# Train the SVM model using training data
svm_model.fit(X_train_tfidf, y_train)

# Make predictions on test data using the trained SVM model
svm_pred = svm_model.predict(X_test_tfidf)

# Print how accurate the SVM model is
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))

# ============================================================================
# STEP 7: Model Evaluation and Comparison
# ============================================================================

# Import metrics for detailed model evaluation
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Import seaborn for heatmap visualization
import seaborn as sns
# Import matplotlib for plotting
import matplotlib.pyplot as plt

# Print header for accuracy comparison
print("\n=== MODEL ACCURACIES ===")
# Print Naive Bayes accuracy
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
# Print Logistic Regression accuracy
print("Logistic Regression Accuracy:", accuracy_score(y_test, log_pred))
# Print SVM accuracy
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))

# Print detailed report for Naive Bayes (precision, recall, f1-score)
print("\n=== NAIVE BAYES REPORT ===")
print(classification_report(y_test, nb_pred))

# Print detailed report for Logistic Regression
print("\n=== LOGISTIC REGRESSION REPORT ===")
print(classification_report(y_test, log_pred))

# Print detailed report for SVM
print("\n=== SVM REPORT ===")
print(classification_report(y_test, svm_pred))

# Create confusion matrix visualization for Naive Bayes
plt.figure(figsize=(5,4))
# Create heatmap showing True/False Positives and Negatives
sns.heatmap(confusion_matrix(y_test, nb_pred), annot=True, fmt='d', cmap="Blues")
# Add title to the confusion matrix
plt.title("Confusion Matrix - Naive Bayes")
# Label the x-axis (what model predicted)
plt.xlabel("Predicted")
# Label the y-axis (what the actual value was)
plt.ylabel("Actual")
# Display the confusion matrix
plt.show()

# Create confusion matrix visualization for Logistic Regression
plt.figure(figsize=(5,4))
# Create heatmap with green color
sns.heatmap(confusion_matrix(y_test, log_pred), annot=True, fmt='d', cmap="Greens")
# Add title
plt.title("Confusion Matrix - Logistic Regression")
# Label x-axis
plt.xlabel("Predicted")
# Label y-axis
plt.ylabel("Actual")
# Display the confusion matrix
plt.show()

# Create confusion matrix visualization for SVM
plt.figure(figsize=(5,4))
# Create heatmap with purple color
sns.heatmap(confusion_matrix(y_test, svm_pred), annot=True, fmt='d', cmap="Purples")
# Add title
plt.title("Confusion Matrix - SVM")
# Label x-axis
plt.xlabel("Predicted")
# Label y-axis
plt.ylabel("Actual")
# Display the confusion matrix
plt.show()

# ============================================================================
# STEP 8: Making Predictions on New Messages
# ============================================================================

# Define a function to predict if a new message is spam or ham
def predict_message(text):
    # Clean the input text using the clean_text function
    cleaned = clean_text(text)
    
    # Convert cleaned text to TF-IDF vector
    vector = tfidf.transform([cleaned])
    
    # Get prediction from Naive Bayes model (returns 0 or 1)
    pred_nb = nb_model.predict(vector)[0]
    # Get prediction from Logistic Regression model (returns 0 or 1)
    pred_log = log_model.predict(vector)[0]
    # Get prediction from SVM model (returns 0 or 1)
    pred_svm = svm_model.predict(vector)[0]
    
    # Print separator line for clarity
    print("\n===============================")
    # Print the original message
    print("Original Text:", text)
    # Print the cleaned message
    print("Cleaned Text:", cleaned)
    # Print another separator
    print("-------------------------------")
    # Print Naive Bayes prediction (SPAM if 1, HAM if 0)
    print("Naive Bayes Prediction:", "SPAM" if pred_nb == 1 else "HAM")
    # Print Logistic Regression prediction
    print("Logistic Regression Prediction:", "SPAM" if pred_log == 1 else "HAM")
    # Print SVM prediction
    print("SVM Prediction:", "SPAM" if pred_svm == 1 else "HAM")
    # Print final separator
    print("===============================\n")

# Test the function with a spam message
predict_message("Congratulations! You won a free iPhone. Click here to claim.")
# Test the function with a legitimate message
predict_message("Hi, don't forget our meeting tomorrow at 2 PM.")
# Test the function with another spam message
predict_message("URGENT! Your account will be suspended unless you verify now.")

# ============================================================================
# STEP 9: Save the best model and TF-IDF Vectorizer (for later use)
# ============================================================================
# (Code to save models would go here)








