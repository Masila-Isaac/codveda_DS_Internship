from sklearn.model_selection import learning_curve
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    RocCurveDisplay
)
from sklearn.multiclass import OneVsRestClassifier
import warnings
warnings.filterwarnings('ignore')

# Load and explore the dataset
print("="*60)
print("IRIS FLOWER CLASSIFICATION - CLASSIFICATION TASK")
print("="*60)

# Load dataset
df_iris = pd.read_csv('../../datasets/iris.csv')
print(f"Dataset shape: {df_iris.shape}")
print(f"Columns: {df_iris.columns.tolist()}")

# Basic information
print("\nDataset Info:")
print(df_iris.info())
print("\nMissing values:")
print(df_iris.isnull().sum())
print("\nBasic statistics:")
print(df_iris.describe())
print("\nClass distribution:")
print(df_iris['species'].value_counts())

# Data Visualization
print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Set up visualization style
plt.style.use('seaborn-v0_8-darkgrid')
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Class distribution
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
plt.suptitle('Feature Distributions by Species', y=1.02, fontsize=16)
plt.show()

# Pairplot for feature relationships
plt.figure(figsize=(12, 8))
sns.pairplot(df_iris, hue='species', palette=colors, markers=['o', 's', 'D'])
plt.suptitle('Feature Relationships by Species', y=1.02, fontsize=16)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
numeric_df = df_iris.drop('species', axis=1)
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm',
            fmt='.2f', square=True, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=16)
plt.tight_layout()
plt.show()

# Box plots for each feature by species
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for idx, feature in enumerate(features):
    df_iris.boxplot(column=feature, by='species', ax=axes[idx],
                    grid=False, patch_artist=True,
                    boxprops=dict(facecolor='lightblue'),
                    medianprops=dict(color='red', linewidth=2))
    axes[idx].set_title(f'{feature.replace("_", " ").title()} by Species')
    axes[idx].set_xlabel('Species')
    axes[idx].set_ylabel(feature.replace('_', ' ').title())
    axes[idx].tick_params(axis='x', rotation=45)

plt.suptitle('Feature Variations Across Species', fontsize=16)
plt.tight_layout()
plt.show()

# Data Preparation
print("\n" + "="*60)
print("DATA PREPARATION FOR MODELING")
print("="*60)

# Encode categorical labels
label_encoder = LabelEncoder()
df_iris['species_encoded'] = label_encoder.fit_transform(df_iris['species'])

print("Label Encoding Mapping:")
for i, species in enumerate(label_encoder.classes_):
    print(f"  {species}: {i}")

# Separate features and target
X = df_iris.drop(['species', 'species_encoded'], axis=1)
y = df_iris['species_encoded']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature names: {X.columns.tolist()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())
print(f"\nTesting class distribution:")
print(pd.Series(y_test).value_counts().sort_index())

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFeatures scaled using StandardScaler")

# Model Training and Evaluation
print("\n" + "="*60)
print("MODEL TRAINING AND EVALUATION")
print("="*60)

# Define classification models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Support Vector Machine': SVC(random_state=42, probability=True),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Store results
results = {}

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    # Train model
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    train_precision = precision_score(
        y_train, y_train_pred, average='weighted')
    test_precision = precision_score(y_test, y_test_pred, average='weighted')

    train_recall = recall_score(y_train, y_train_pred, average='weighted')
    test_recall = recall_score(y_test, y_test_pred, average='weighted')

    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')

    # Cross-validation
    cv_scores = cross_val_score(
        model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    # Store results
    results[model_name] = {
        'model': model,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'train_precision': train_precision,
        'test_precision': test_precision,
        'train_recall': train_recall,
        'test_recall': test_recall,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'y_test_pred': y_test_pred
    }

    print(f"  Training Accuracy: {train_accuracy:.4f}")
    print(f"  Testing Accuracy:  {test_accuracy:.4f}")
    print(f"  Testing F1-Score:  {test_f1:.4f}")
    print(f"  CV Accuracy Mean:  {cv_mean:.4f} (±{cv_std:.4f})")

# Performance Comparison
print("\n" + "="*60)
print("MODEL PERFORMANCE COMPARISON")
print("="*60)

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Train_Accuracy': [results[m]['train_accuracy'] for m in results],
    'Test_Accuracy': [results[m]['test_accuracy'] for m in results],
    'Test_Precision': [results[m]['test_precision'] for m in results],
    'Test_Recall': [results[m]['test_recall'] for m in results],
    'Test_F1_Score': [results[m]['test_f1'] for m in results],
    'CV_Accuracy_Mean': [results[m]['cv_mean'] for m in results]
}).sort_values('Test_Accuracy', ascending=False)

print(comparison_df.to_string(index=False))

# Visualize model performance
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Accuracy Comparison
axes[0, 0].barh(comparison_df['Model'], comparison_df['Test_Accuracy'],
                color='steelblue')
axes[0, 0].set_xlabel('Accuracy Score (Higher is Better)')
axes[0, 0].set_title('Model Accuracy on Test Data')
axes[0, 0].set_xlim([0.8, 1.0])
axes[0, 0].axvline(x=0.9, color='green', linestyle='--', alpha=0.5)
axes[0, 0].axvline(x=0.95, color='red', linestyle='--', alpha=0.5)

# F1-Score Comparison
axes[0, 1].barh(comparison_df['Model'], comparison_df['Test_F1_Score'],
                color='coral')
axes[0, 1].set_xlabel('F1-Score (Higher is Better)')
axes[0, 1].set_title('Model F1-Scores on Test Data')
axes[0, 1].set_xlim([0.8, 1.0])

# CV Scores Comparison
axes[1, 0].barh(comparison_df['Model'], comparison_df['CV_Accuracy_Mean'],
                color='mediumseagreen')
axes[1, 0].set_xlabel('Cross-Validation Accuracy')
axes[1, 0].set_title('Model Cross-Validation Performance')
axes[1, 0].set_xlim([0.8, 1.0])

# Confusion Matrix for best model
best_model_name = comparison_df.iloc[0]['Model']
best_cm = confusion_matrix(y_test, results[best_model_name]['y_test_pred'])

sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            cbar_kws={"shrink": 0.8})
axes[1, 1].set_title(f'Confusion Matrix - {best_model_name}')
axes[1, 1].set_ylabel('True Label')
axes[1, 1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.show()

# Detailed Classification Report for best model
print(f"\nDetailed Classification Report for {best_model_name}:")
print("="*60)
print(classification_report(y_test, results[best_model_name]['y_test_pred'],
                            target_names=label_encoder.classes_))

# ROC Curves for multiclass classification
print("\n" + "="*60)
print("ROC CURVE ANALYSIS")
print("="*60)

# Train OneVsRest classifier for ROC curves
ovr_classifier = OneVsRestClassifier(
    LogisticRegression(random_state=42, max_iter=1000))
ovr_classifier.fit(X_train_scaled, y_train)
y_pred_prob_ovr = ovr_classifier.predict_proba(X_test_scaled)

# Plot ROC curves for each class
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
                 label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[i].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[i].set_xlim([0.0, 1.0])
    axes[i].set_ylim([0.0, 1.05])
    axes[i].set_xlabel('False Positive Rate')
    axes[i].set_ylabel('True Positive Rate')
    axes[i].set_title(f'ROC Curve - {species_name}')
    axes[i].legend(loc="lower right")
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Feature Importance Analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# For tree-based models
if hasattr(results[best_model_name]['model'], 'feature_importances_'):
    importances = results[best_model_name]['model'].feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    print("Feature Importance from Best Model:")
    print(feature_importance_df.to_string(index=False))

    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance_df, x='Importance', y='Feature',
                palette='viridis')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()

# For linear models (Logistic Regression)
elif best_model_name == 'Logistic Regression':
    coefficients = results[best_model_name]['model'].coef_
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Setosa_Coefficient': coefficients[0],
        'Versicolor_Coefficient': coefficients[1],
        'Virginica_Coefficient': coefficients[2]
    })

    print("Logistic Regression Coefficients:")
    print(coef_df.to_string(index=False))

    # Plot coefficients
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    species_names = label_encoder.classes_

    for i, species in enumerate(species_names):
        axes[i].barh(X.columns, coefficients[i], color='steelblue')
        axes[i].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        axes[i].set_xlabel('Coefficient Value')
        axes[i].set_title(f'{species} - Feature Coefficients')

    plt.tight_layout()
    plt.show()

# Hyperparameter Tuning
print("\n" + "="*60)
print("HYPERPARAMETER TUNING FOR BEST MODEL")
print("="*60)

if best_model_name == 'Random Forest':
    print("Performing hyperparameter tuning for Random Forest...")

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf_tuned = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf_tuned, param_grid, cv=5,
                               scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train_scaled, y_train)

    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")

    # Evaluate tuned model
    tuned_model = grid_search.best_estimator_
    y_test_pred_tuned = tuned_model.predict(X_test_scaled)
    test_accuracy_tuned = accuracy_score(y_test, y_test_pred_tuned)

    print(f"Tuned Model Test Accuracy: {test_accuracy_tuned:.4f}")
    print(
        f"Improvement in Accuracy: {(test_accuracy_tuned - results[best_model_name]['test_accuracy']):.4f}")

# Model Deployment - Making Predictions
print("\n" + "="*60)
print("MAKING PREDICTIONS WITH THE MODEL")
print("="*60)

# Get best model
best_model = results[best_model_name]['model']

# Example predictions
print("Example Flower Measurements:")
examples = [
    {'sepal_length': 5.1, 'sepal_width': 3.5,
        'petal_length': 1.4, 'petal_width': 0.2},  # Setosa
    {'sepal_length': 6.0, 'sepal_width': 2.7,
        'petal_length': 5.1, 'petal_width': 1.6},  # Versicolor
    {'sepal_length': 7.2, 'sepal_width': 3.0,
        'petal_length': 5.8, 'petal_width': 1.6}   # Virginica
]

for i, example in enumerate(examples):
    example_df = pd.DataFrame([example])
    example_scaled = scaler.transform(example_df)

    prediction = best_model.predict(example_scaled)[0]
    prediction_proba = best_model.predict_proba(example_scaled)[0]

    print(f"\nExample {i+1}:")
    print(f"  Features: Sepal={example['sepal_length']}x{example['sepal_width']}cm, "
          f"Petal={example['petal_length']}x{example['petal_width']}cm")
    print(
        f"  Predicted Species: {label_encoder.inverse_transform([prediction])[0]}")
    print(f"  Prediction Probabilities:")
    for j, species in enumerate(label_encoder.classes_):
        print(f"    {species}: {prediction_proba[j]:.4f}")

# Show predictions on test set
predictions_df = pd.DataFrame({
    'Actual_Species': label_encoder.inverse_transform(y_test),
    'Predicted_Species': label_encoder.inverse_transform(results[best_model_name]['y_test_pred']),
    'Is_Correct': y_test == results[best_model_name]['y_test_pred']
})

print(f"\nTest Set Predictions using {best_model_name}:")
print(predictions_df.head(10))

# Calculate overall prediction statistics
correct_predictions = predictions_df['Is_Correct'].sum()
total_predictions = len(predictions_df)
accuracy_percentage = (correct_predictions / total_predictions) * 100

print(f"\nPrediction Statistics:")
print(f"  Correct Predictions: {correct_predictions}/{total_predictions}")
print(f"  Accuracy: {accuracy_percentage:.2f}%")

# Show misclassified samples if any
misclassified = predictions_df[~predictions_df['Is_Correct']]
if not misclassified.empty:
    print(f"\nMisclassified Samples ({len(misclassified)}):")
    print(misclassified)
else:
    print("\nAll predictions are correct!")

# Learning Curve Analysis (optional)

train_sizes, train_scores, test_scores = learning_curve(
    best_model, X_train_scaled, y_train, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
)

train_scores_mean = np.mean(train_scores, axis=1)
train_scores_std = np.std(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
test_scores_std = np.std(test_scores, axis=1)

plt.figure(figsize=(10, 6))
plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                 train_scores_mean + train_scores_std, alpha=0.1, color='blue')
plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                 test_scores_mean + test_scores_std, alpha=0.1, color='orange')
plt.plot(train_sizes, train_scores_mean, 'o-',
         color='blue', label='Training score')
plt.plot(train_sizes, test_scores_mean, 'o-',
         color='orange', label='Cross-validation score')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy Score')
plt.title(f'Learning Curve - {best_model_name}')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("CLASSIFICATION TASK COMPLETED SUCCESSFULLY!")
print("="*60)
