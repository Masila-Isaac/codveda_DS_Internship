import warnings
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# Load the Iris dataset
df_iris = pd.read_csv('../../datasets/iris.csv')

# Show first few rows to understand data structure
print("Dataset Preview:")
print(df_iris.head())
print(f"\nDataset Shape: {df_iris.shape}")
print(f"\nColumn Names: {df_iris.columns.tolist()}")
print(f"\nMissing Values:\n{df_iris.isnull().sum()}")

# Visualize class distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Class distribution bar plot
species_counts = df_iris['species'].value_counts()
axes[0, 0].bar(species_counts.index, species_counts.values,
               color=['skyblue', 'lightgreen', 'salmon'])
axes[0, 0].set_title('Species Distribution')
axes[0, 0].set_ylabel('Number of Samples')
axes[0, 0].tick_params(axis='x', rotation=45)

# Feature distributions by species
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
colors = {'setosa': 'skyblue',
          'versicolor': 'lightgreen', 'virginica': 'salmon'}

for idx, feature in enumerate(features):
    row = (idx + 1) // 3
    col = (idx + 1) % 3
    for species in colors.keys():
        species_data = df_iris[df_iris['species'] == species][feature]
        axes[row, col].hist(species_data, alpha=0.5,
                            label=species, color=colors[species])
    axes[row, col].set_title(
        f'{feature.replace("_", " ").title()} Distribution')
    axes[row, col].set_xlabel(feature.replace('_', ' ').title())
    axes[row, col].set_ylabel('Frequency')
    if idx == 0:
        axes[row, col].legend()

plt.tight_layout()
plt.show()

# Pairplot for feature relationships
sns.pairplot(df_iris, hue='species', palette=colors)
plt.suptitle('Feature Relationships by Species', y=1.02)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
numeric_df = df_iris.drop('species', axis=1)
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm',
            fmt='.2f', square=True, cbar_kws={"shrink": 0.8})
plt.title('Correlation Between Features')
plt.tight_layout()
plt.show()

# Data Preparation
print("\n" + "="*60)
print("PREPARING DATA FOR MODELING")
print("="*60)

# Convert species names to numeric labels
label_encoder = LabelEncoder()
df_iris['species_encoded'] = label_encoder.fit_transform(df_iris['species'])

print("Label Encoding:")
for i, species in enumerate(label_encoder.classes_):
    print(f"  {species}: {i}")

# Separate features (X) and target (y)
X = df_iris.drop(['species', 'species_encoded'], axis=1)
y = df_iris['species_encoded']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Scale features for better model performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled using StandardScaler")

# Train and evaluate multiple classifiers
print("\n" + "="*60)
print("TRAINING AND EVALUATING CLASSIFIERS")
print("="*60)

# Define classifiers to compare
classifiers = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(random_state=42, probability=True)
}

# Store results for comparison
results = {}

for clf_name, clf in classifiers.items():
    print(f"\n{clf_name}:")

    # Train model
    clf.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = clf.predict(X_test_scaled)

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Cross-validation scores
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    # Store results
    results[clf_name] = {
        'model': clf,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'y_pred': y_pred
    }

    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  Cross-validation: {cv_mean:.4f} (±{cv_std:.4f})")

# Compare classifier performance
print("\n" + "="*60)
print("PERFORMANCE COMPARISON")
print("="*60)

# Create comparison table
comparison_df = pd.DataFrame({
    'Classifier': results.keys(),
    'Accuracy': [results[clf]['accuracy'] for clf in results],
    'Precision': [results[clf]['precision'] for clf in results],
    'Recall': [results[clf]['recall'] for clf in results],
    'F1-Score': [results[clf]['f1_score'] for clf in results],
    'CV_Mean': [results[clf]['cv_mean'] for clf in results]
}).sort_values('Accuracy', ascending=False)

print(comparison_df.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Accuracy comparison
axes[0, 0].bar(comparison_df['Classifier'], comparison_df['Accuracy'],
               color=['blue', 'green', 'orange', 'red'])
axes[0, 0].set_title('Model Accuracy Comparison')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].set_ylim([0.9, 1.0])
axes[0, 0].tick_params(axis='x', rotation=45)

# F1-Score comparison
axes[0, 1].bar(comparison_df['Classifier'], comparison_df['F1-Score'],
               color=['blue', 'green', 'orange', 'red'])
axes[0, 1].set_title('Model F1-Score Comparison')
axes[0, 1].set_ylabel('F1-Score')
axes[0, 1].set_ylim([0.9, 1.0])
axes[0, 1].tick_params(axis='x', rotation=45)

# Cross-validation comparison
axes[1, 0].bar(comparison_df['Classifier'], comparison_df['CV_Mean'],
               color=['blue', 'green', 'orange', 'red'])
axes[1, 0].set_title('Cross-Validation Performance')
axes[1, 0].set_ylabel('CV Mean Score')
axes[1, 0].set_ylim([0.9, 1.0])
axes[1, 0].tick_params(axis='x', rotation=45)

# Confusion matrix for best model
best_clf_name = comparison_df.iloc[0]['Classifier']
best_cm = confusion_matrix(y_test, results[best_clf_name]['y_pred'])

sns.heatmap(best_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1, 1],
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
axes[1, 1].set_title(f'Confusion Matrix - {best_clf_name}')
axes[1, 1].set_ylabel('Actual Species')
axes[1, 1].set_xlabel('Predicted Species')

plt.tight_layout()
plt.show()

# ROC curves for multiclass classification
print("\n" + "="*60)
print("ROC ANALYSIS (ONE-VS-REST)")
print("="*60)

# Train OneVsRest classifier for ROC curves
ovr_classifier = OneVsRestClassifier(
    LogisticRegression(random_state=42, max_iter=1000))
ovr_classifier.fit(X_train_scaled, y_train)
y_pred_prob_ovr = ovr_classifier.predict_proba(X_test_scaled)

# Plot ROC curves for each species
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, species_name in enumerate(label_encoder.classes_):
    # Convert to binary classification for current species
    y_test_binary = (y_test == i).astype(int)
    y_prob_binary = y_pred_prob_ovr[:, i]

    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(y_test_binary, y_prob_binary)
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve
    axes[i].plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'AUC = {roc_auc:.3f}')
    axes[i].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[i].set_xlim([0.0, 1.0])
    axes[i].set_ylim([0.0, 1.05])
    axes[i].set_xlabel('False Positive Rate')
    axes[i].set_ylabel('True Positive Rate')
    axes[i].set_title(f'ROC Curve - {species_name}')
    axes[i].legend(loc="lower right")
    axes[i].grid(True)

plt.tight_layout()
plt.show()

# Feature importance analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Get feature importance from Random Forest
rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("Random Forest Feature Importance:")
print(feature_importance.to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='Importance',
            y='Feature', palette='viridis')
plt.title('Feature Importance for Species Prediction')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()

# Make predictions with best model
print("\n" + "="*60)
print("MAKING PREDICTIONS")
print("="*60)

# Select best performing model
best_model_name = comparison_df.iloc[0]['Classifier']
best_model = results[best_model_name]['model']

# Create predictions dataframe
test_predictions = pd.DataFrame({
    'Actual_Species': label_encoder.inverse_transform(y_test),
    'Predicted_Species': label_encoder.inverse_transform(results[best_model_name]['y_pred']),
    'Is_Correct': y_test == results[best_model_name]['y_pred']
})

print(f"Best Model: {best_model_name}")
print(f"\nPrediction Results:")
print(
    f"  Correct: {test_predictions['Is_Correct'].sum()}/{len(test_predictions)}")
print(f"  Accuracy: {test_predictions['Is_Correct'].mean():.2%}")

# Show sample predictions
print("\nSample Predictions:")
print(test_predictions.head(10))

# Example prediction for new flower
print("\nExample: Predicting new flower measurements")
print("-" * 40)

# Example 1: Setosa characteristics
setosa_example = np.array([[5.1, 3.5, 1.4, 0.2]])
setosa_scaled = scaler.transform(setosa_example)
setosa_pred = best_model.predict(setosa_scaled)
setosa_proba = best_model.predict_proba(setosa_scaled)

print(f"Flower 1 (likely Setosa):")
print(
    f"  Features: Sepal={setosa_example[0][0]}cm, Petal={setosa_example[0][2]}cm")
print(f"  Predicted: {label_encoder.inverse_transform(setosa_pred)[0]}")
print(f"  Confidence: {setosa_proba[0].max():.2%}")

# Example 2: Virginica characteristics
virginica_example = np.array([[6.7, 3.0, 5.2, 2.3]])
virginica_scaled = scaler.transform(virginica_example)
virginica_pred = best_model.predict(virginica_scaled)
virginica_proba = best_model.predict_proba(virginica_scaled)

print(f"\nFlower 2 (likely Virginica):")
print(
    f"  Features: Sepal={virginica_example[0][0]}cm, Petal={virginica_example[0][2]}cm")
print(f"  Predicted: {label_encoder.inverse_transform(virginica_pred)[0]}")
print(f"  Confidence: {virginica_proba[0].max():.2%}")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
