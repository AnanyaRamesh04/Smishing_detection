import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import nltk
import joblib

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Load the dataset
file_path = r'C:\Users\srajd\OneDrive\html and css\smishing_detection\combined_dataset.csv'
dataset = pd.read_csv(file_path)

# Drop rows with missing values
dataset.dropna(subset=['text'], inplace=True)

# Drop rows where the target is NaN
dataset = dataset.dropna(subset=['target'])

# Ensure target column only contains 'ham' or 'smish'
dataset = dataset[dataset['target'].isin(['ham', 'smish'])]

# Text preprocessing
def preprocess_text(text):
    # Lowercase the text
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenize text
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    return ' '.join(tokens)

# Apply preprocessing
dataset['text'] = dataset['text'].apply(preprocess_text)

# Split the data into features and labels
X = dataset['text']
y = dataset['target']

# Convert labels to binary format (e.g., 0 for 'ham' and 1 for 'smish')
y = y.map({'ham': 0, 'smish': 1})

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert text data into TF-IDF features
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_tfidf, y_train)

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Classification Report:\n", classification_rep)

# Save the trained model and the TF-IDF vectorizer as .pkl files
joblib.dump(model, 'smishing_model.pkl')
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')
