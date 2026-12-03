import mlflow
import pandas as pd
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
import os
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np
import dagshub
from sklearn.naive_bayes import MultinomialNB


dagshub.init(repo_owner='Aditya-Dalania', repo_name='mlfow-dagshub-demo', mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/Aditya-Dalania/mlfow-dagshub-demo.mlflow")

#Load the dataset

df = pd.read_csv('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv').drop(columns=['tweet_id'])

def lemmatization(text):
    """Lemmatize the text."""
    lemmatizer = WordNetLemmatizer()
    text = text.split()
    text = [lemmatizer.lemmatize(word) for word in text]
    return " ".join(text)

def remove_stop_words(text):
    """Remove stop words from the text."""
    stop_words = set(stopwords.words("english"))
    text = [word for word in str(text).split() if word not in stop_words]
    return " ".join(text)

def removing_numbers(text):
    """Remove numbers from the text."""
    text = ''.join([char for char in text if not char.isdigit()])
    return text

def lower_case(text):
    """Convert text to lower case."""
    text = text.split()
    text = [word.lower() for word in text]
    return " ".join(text)

def removing_punctuations(text):
    """Remove punctuations from the text."""
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = text.replace('؛', "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def removing_urls(text):
    """Remove URLs from the text."""
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def normalize_text(df):
    """Normalize the text data."""
    try:
        df['content'] = df['content'].apply(lower_case)
        df['content'] = df['content'].apply(remove_stop_words)
        df['content'] = df['content'].apply(removing_numbers)
        df['content'] = df['content'].apply(removing_punctuations)
        df['content'] = df['content'].apply(removing_urls)
        df['content'] = df['content'].apply(lemmatization)
        return df
    except Exception as e:
        print(f'Error during text normalization: {e}')
        raise

# Normalize the text data

df = normalize_text(df)

x = df['sentiment'].isin(['happiness', 'sadness'])
df = df[x]
df['sentiment'] = df['sentiment'].map({'happiness': 1, 'sadness': 0})

mlflow.set_experiment("BOW vs TFIDF")

# Define the vectorizers for Bag of Words (BOW) and TF-IDF
vectorizers = {
    "bow": CountVectorizer(),
    "tfidf": TfidfVectorizer()
}

# Define the models for BOW and TF-IDF
models = {
    'Logistic Regression': LogisticRegression(),
    'Multinomial Naive Bayes': MultinomialNB(),
    'Random Forest Classifier': RandomForestClassifier(),
    'Gradient Boosting Classifier': GradientBoostingClassifier()
}

with mlflow.start_run(run_name="BOW vs TFIDF") as Parent_run:
    for model_name, model in models.items():
        for vectorizer_name, vectorizer in vectorizers.items():
            with mlflow.start_run(run_name=f"{model_name} with {vectorizer_name}", nested=True) as child_run:
                # Vectorize the text data
                X = vectorizer.fit_transform(df['content'])
                y = df['sentiment']

                # Split the data into training and testing sets
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                # Train the model
                model.fit(X_train, y_train)

                # Make predictions
                y_pred = model.predict(X_test)

                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)

                # Log preprocessing parameters
                mlflow.log_param("model", model_name)
                mlflow.log_param("vectorizer", vectorizer_name)
                mlflow.log_param("test_size", 0.2)

                # Log metrics
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1_score", f1)

                # Log model parameters
                if model_name == 'Logistic Regression':
                    mlflow.log_param("C", model.C)
                elif model_name == 'Random Forest Classifier':
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("max_depth", model.max_depth)
                elif model_name == 'Gradient Boosting Classifier':
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("learning_rate", model.learning_rate)
                    mlflow.log_param("max_depth", model.max_depth)
                elif model_name == 'Multinomial Naive Bayes':
                    mlflow.log_param("alpha", model.alpha)
                elif model_name == 'XGBoost Classifier':
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("learning_rate", model.learning_rate)

                # Log the model
                mlflow.sklearn.log_model(
                    model,
                    name="model",  # also fixes the artifact_path deprecation warning
                    skops_trusted_types=["sklearn.tree._tree.Tree"]
                )


                # save the log the file
                mlflow.log_artifact(__file__)

                # print the result
                print(f"Model: {model_name}, Vectorizer: {vectorizer_name}, Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1 Score: {f1}")

