import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import warnings

warnings.filterwarnings('ignore')

# Download NLTK data if needed
for resource in ['tokenizers/punkt', 'corpora/stopwords', 'corpora/wordnet']:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split('/')[-1])

print("NATURAL LANGUAGE PROCESSING - SENTIMENT ANALYSIS")
print("-" * 70)

# Load dataset - CORRECTED PATH based on your folder structure
df = pd.read_csv('../../Churn Prdiction Data/datasets/Sentiment_dataset.csv')
print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Path: ../../Churn Prdiction Data/datasets/Sentiment_dataset.csv")

print("\nDataset Overview:")
print(f"Columns: {list(df.columns)}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

print("\nMissing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0]
      if df.isnull().sum().any() else "No missing values found")

print("\nSample Posts:")
print(df[['Text', 'Sentiment']].head(10))

print("\n" + "="*70)
print("SENTIMENT DISTRIBUTION ANALYSIS")
print("="*70)

sentiment_counts = df['Sentiment'].value_counts()
print(f"\nUnique Sentiments: {len(sentiment_counts)}")
print("\nSentiment Distribution:")
for sentiment, count in sentiment_counts.head(15).items():
    percentage = (count / len(df)) * 100
    print(f"  {sentiment}: {count} ({percentage:.1f}%)")

# Plot top sentiments
plt.figure(figsize=(12, 6))
top_sentiments = sentiment_counts.head(15)
bars = plt.bar(range(len(top_sentiments)), top_sentiments.values,
               color='skyblue', edgecolor='black')
plt.xticks(range(len(top_sentiments)),
           top_sentiments.index, rotation=45, ha='right')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.title('Top 15 Sentiment Categories')
for bar, count in zip(bars, top_sentiments.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             str(count), ha='center', va='bottom')
plt.tight_layout()
plt.savefig('sentiment_distribution.png', dpi=150)
plt.show()
print("Saved: sentiment_distribution.png")

print("\n" + "="*70)
print("TEXT PREPROCESSING")
print("="*70)


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        text = ' '.join(text.split())
        return text

    def remove_stopwords(self, text):
        words = text.split()
        words = [w for w in words if w not in self.stop_words]
        return ' '.join(words)

    def apply_lemmatization(self, text):
        words = text.split()
        words = [self.lemmatizer.lemmatize(w) for w in words]
        return ' '.join(words)

    def preprocess(self, text):
        text = self.clean_text(text)
        text = self.remove_stopwords(text)
        text = self.apply_lemmatization(text)
        return text


preprocessor = TextPreprocessor()

print("\nApplying text preprocessing...")
df['Cleaned_Text'] = df['Text'].apply(lambda x: preprocessor.preprocess(x))

print("\nPreprocessing Example:")
for i in range(min(3, len(df))):
    print(f"\n  Original: {df['Text'].iloc[i][:100]}...")
    print(f"  Cleaned : {df['Cleaned_Text'].iloc[i][:100]}...")

print("\n" + "="*70)
print("GROUPING SENTIMENTS")
print("="*70)


def group_sentiment(sentiment):
    sentiment = str(sentiment).lower()

    positive_words = ['positive', 'happy', 'joy', 'love', 'excited', 'grateful', 'good', 'great',
                      'amazing', 'wonderful', 'fantastic', 'excellent', 'fun', 'enjoy']

    negative_words = ['negative', 'sad', 'angry', 'hate', 'terrible', 'bad', 'awful', 'worst',
                      'disappointed', 'frustrated', 'upset', 'depressed', 'fear', 'anxiety']

    neutral_words = ['neutral', 'indifference', 'curiosity', 'confusion', 'numbness', 'melancholy',
                     'nostalgia', 'ambivalence', 'contemplation']

    for word in positive_words:
        if word in sentiment:
            return 'Positive'
    for word in negative_words:
        if word in sentiment:
            return 'Negative'
    for word in neutral_words:
        if word in sentiment:
            return 'Neutral'
    return 'Other'


print("\nGrouping into broader categories...")
df['Sentiment_Group'] = df['Sentiment'].apply(group_sentiment)

group_counts = df['Sentiment_Group'].value_counts()
print("\nGrouped Distribution:")
for group, count in group_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {group}: {count} ({percentage:.1f}%)")

# Plot grouped distribution
plt.figure(figsize=(8, 6))
colors = {'Positive': 'green', 'Negative': 'red',
          'Neutral': 'gray', 'Other': 'orange'}
group_colors = [colors.get(g, 'blue') for g in group_counts.index]
plt.pie(group_counts.values, labels=group_counts.index, autopct='%1.1f%%',
        colors=group_colors, startangle=90)
plt.title('Sentiment Distribution - Grouped Categories')
plt.tight_layout()
plt.savefig('grouped_sentiment_distribution.png', dpi=150)
plt.show()
print("Saved: grouped_sentiment_distribution.png")

print("\n" + "="*70)
print("TF-IDF VECTORIZATION")
print("="*70)

X = df['Cleaned_Text'].values
y = df['Sentiment_Group'].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"\nTarget Classes: {label_encoder.classes_}")
print(
    f"Encoded mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.8
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"\nTF-IDF train shape: {X_train_tfidf.shape}")
print(f"TF-IDF test shape: {X_test_tfidf.shape}")
print(f"Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")

feature_names = tfidf_vectorizer.get_feature_names_out()
print("\nTop 20 features:")
for i, feature in enumerate(feature_names[:20]):
    print(f"  {i+1}. {feature}")

print("\n" + "="*70)
print("MODEL TRAINING")
print("="*70)

models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Linear SVM': LinearSVC(max_iter=2000, random_state=42, dual=False)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    results[name] = {
        'accuracy': accuracy,
        'f1_score': f1,
        'model': model,
        'predictions': y_pred
    }

    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1-Score: {f1:.4f}")

    print(f"\n  Classification Report:")
    report = classification_report(
        y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    print(report_df.round(3))

print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results],
    'F1-Score': [results[m]['f1_score'] for m in results]
})
comparison_df = comparison_df.sort_values('F1-Score', ascending=False)

print("\nModel Rankings:")
print(comparison_df.to_string(index=False))

# Plot comparison
plt.figure(figsize=(10, 6))
x = np.arange(len(comparison_df))
width = 0.35

plt.bar(x - width/2, comparison_df['Accuracy'], width,
        label='Accuracy', color='skyblue', edgecolor='black')
plt.bar(x + width/2, comparison_df['F1-Score'], width,
        label='F1-Score', color='lightgreen', edgecolor='black')

plt.xlabel('Model')
plt.ylabel('Score')
plt.title('Model Performance Comparison')
plt.xticks(x, comparison_df['Model'], rotation=45, ha='right')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

for i, v in enumerate(comparison_df['Accuracy']):
    plt.text(i - width/2, v + 0.01, f'{v:.3f}',
             ha='center', va='bottom', fontsize=9)
for i, v in enumerate(comparison_df['F1-Score']):
    plt.text(i + width/2, v + 0.01, f'{v:.3f}',
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()
print("Saved: model_comparison.png")

print("\n" + "="*70)
print("BEST MODEL ANALYSIS")
print("="*70)

best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']
best_predictions = results[best_model_name]['predictions']

print(f"\nBest Model: {best_model_name}")

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix - {best_model_name}')
plt.tight_layout()
plt.savefig('confusion_matrix_best_model.png', dpi=150)
plt.show()
print("Saved: confusion_matrix_best_model.png")

print("\n" + "="*70)
print("TESTING WITH CUSTOM TEXTS")
print("="*70)


def predict_sentiment(text, model, vectorizer, encoder):
    cleaned = preprocessor.preprocess(text)
    vectorized = vectorizer.transform([cleaned])
    pred_encoded = model.predict(vectorized)[0]
    sentiment = encoder.inverse_transform([pred_encoded])[0]

    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(vectorized)[0]
        confidence = max(proba)
    else:
        confidence = None

    return sentiment, confidence


test_texts = [
    "I absolutely love this product! It's amazing and made my day!",
    "This is the worst experience ever. I'm so disappointed and angry.",
    "The movie was okay, nothing special but not terrible either.",
    "I'm feeling curious about what will happen next in this story.",
    "Just another regular day at work, nothing exciting happened."
]

print("\nPredictions:")
for text in test_texts:
    sentiment, confidence = predict_sentiment(
        text, best_model, tfidf_vectorizer, label_encoder)
    print(f"\n  Text: {text}")
    print(f"  Sentiment: {sentiment}")
    if confidence:
        print(f"  Confidence: {confidence:.2%}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

summary = f"""
NATURAL LANGUAGE PROCESSING - SENTIMENT ANALYSIS SUMMARY
========================================================

DATASET:
--------
Total samples: {len(df)}
Original sentiments: {len(sentiment_counts)}
Grouped sentiments: {len(group_counts)}
Text length: {df['Text'].str.len().min()} - {df['Text'].str.len().max()} characters
Dataset path: ../../Churn Prdiction Data/datasets/Sentiment_dataset.csv

PREPROCESSING:
-------------
Removed: URLs, mentions, punctuation, numbers, stopwords
Applied: Lemmatization
Vocabulary size: {len(set(' '.join(df['Cleaned_Text']).split()))}

FEATURE ENGINEERING:
-------------------
Method: TF-IDF
Features: {tfidf_vectorizer.max_features}
N-grams: Unigrams and bigrams
Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}

BEST MODEL:
----------
Model: {best_model_name}
Accuracy: {results[best_model_name]['accuracy']:.4f}
F1-Score: {results[best_model_name]['f1_score']:.4f}

MODEL RANKINGS:
--------------
{comparison_df.to_string(index=False)}

FILES SAVED:
-----------
1. sentiment_distribution.png
2. grouped_sentiment_distribution.png
3. model_comparison.png
4. confusion_matrix_best_model.png
5. sentiment_analysis_report.txt
"""

print(summary)

with open('sentiment_analysis_report.txt', 'w') as f:
    f.write(summary)

print("\nSentiment Analysis Complete!")
print("Report saved to: sentiment_analysis_report.txt")
print("Visualizations saved in current directory")
