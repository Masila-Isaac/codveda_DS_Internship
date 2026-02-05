import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Load and explore the dataset
print("="*60)
print("HOUSE PRICE PREDICTION - REGRESSION TASK")
print("="*60)

# Load dataset - note: need to check actual column names
df_house = pd.read_csv('../../datasets/house Prediction Data Set.csv',
                       delim_whitespace=True, header=None)

# Based on Boston Housing dataset structure
column_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

df_house.columns = column_names
print(f"Dataset shape: {df_house.shape}")
print(f"Columns: {df_house.columns.tolist()}")

# Basic information
print("\nDataset Info:")
print(df_house.info())
print("\nMissing values:")
print(df_house.isnull().sum())
print("\nBasic statistics:")
print(df_house.describe())

# Data Visualization
print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Set up visualization style
plt.style.use('seaborn-v0_8-darkgrid')
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
axes = axes.ravel()

# Plot each feature distribution
for idx, col in enumerate(df_house.columns):
    if idx < len(axes):
        axes[idx].hist(df_house[col], bins=30, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col} Distribution')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')

plt.tight_layout()
plt.suptitle('Feature Distributions', y=1.02, fontsize=16)
plt.show()

# Correlation matrix
plt.figure(figsize=(14, 10))
correlation_matrix = df_house.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f',
            cmap='coolwarm', square=True, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=16)
plt.tight_layout()
plt.show()

# Target variable distribution
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(df_house['MEDV'], bins=30, edgecolor='black',
         alpha=0.7, color='skyblue')
plt.title('House Price Distribution (MEDV)')
plt.xlabel('Median Value ($1000s)')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
sns.boxplot(y=df_house['MEDV'])
plt.title('House Price Box Plot')
plt.ylabel('Median Value ($1000s)')
plt.tight_layout()
plt.show()

# Most important correlations with target
correlations = correlation_matrix['MEDV'].sort_values(ascending=False)
print("\nTop correlations with MEDV (House Price):")
print(correlations)

# Scatter plots for top correlated features
top_features = correlations.index[1:5]  # Exclude MEDV itself
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for idx, feature in enumerate(top_features):
    axes[idx].scatter(df_house[feature], df_house['MEDV'],
                      alpha=0.6, edgecolor='black')
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('MEDV (Price)')
    axes[idx].set_title(f'{feature} vs House Price')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Data Preparation
print("\n" + "="*60)
print("DATA PREPARATION FOR MODELING")
print("="*60)

# Separate features and target
X = df_house.drop('MEDV', axis=1)
y = df_house['MEDV']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled using StandardScaler")

# Model Training and Evaluation
print("\n" + "="*60)
print("MODEL TRAINING AND EVALUATION")
print("="*60)

# Define regression models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.01),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Support Vector Regressor': SVR(kernel='rbf')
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
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)

    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train,
                                cv=5, scoring='r2')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    # Store results
    results[model_name] = {
        'model': model,
        'train_mse': train_mse,
        'test_mse': test_mse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'y_test_pred': y_test_pred
    }

    print(f"  Training R²: {train_r2:.4f}")
    print(f"  Testing R²:  {test_r2:.4f}")
    print(f"  Testing MSE: {test_mse:.4f}")
    print(f"  Testing MAE: {test_mae:.4f}")
    print(f"  CV R² Mean:  {cv_mean:.4f} (±{cv_std:.4f})")

# Performance Comparison
print("\n" + "="*60)
print("MODEL PERFORMANCE COMPARISON")
print("="*60)

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Train_R2': [results[m]['train_r2'] for m in results],
    'Test_R2': [results[m]['test_r2'] for m in results],
    'Test_MSE': [results[m]['test_mse'] for m in results],
    'Test_MAE': [results[m]['test_mae'] for m in results],
    'CV_R2_Mean': [results[m]['cv_mean'] for m in results]
}).sort_values('Test_R2', ascending=False)

print(comparison_df.to_string(index=False))

# Visualize model performance
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# R² Comparison
axes[0, 0].barh(comparison_df['Model'], comparison_df['Test_R2'],
                color='steelblue')
axes[0, 0].set_xlabel('R² Score (Higher is Better)')
axes[0, 0].set_title('Model R² Scores on Test Data')
axes[0, 0].axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
axes[0, 0].axvline(x=0.8, color='green', linestyle='--', alpha=0.5)

# MSE Comparison
axes[0, 1].barh(comparison_df['Model'], comparison_df['Test_MSE'],
                color='coral')
axes[0, 1].set_xlabel('Mean Squared Error (Lower is Better)')
axes[0, 1].set_title('Model MSE on Test Data')

# CV Scores Comparison
axes[1, 0].barh(comparison_df['Model'], comparison_df['CV_R2_Mean'],
                color='mediumseagreen')
axes[1, 0].set_xlabel('Cross-Validation R² Score')
axes[1, 0].set_title('Model Cross-Validation Performance')

# Actual vs Predicted for best model
best_model_name = comparison_df.iloc[0]['Model']
best_y_pred = results[best_model_name]['y_test_pred']

axes[1, 1].scatter(y_test, best_y_pred, alpha=0.6, edgecolor='black')
axes[1, 1].plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()],
                'r--', lw=2, label='Perfect Prediction')
axes[1, 1].set_xlabel('Actual Prices')
axes[1, 1].set_ylabel('Predicted Prices')
axes[1, 1].set_title(f'Actual vs Predicted - {best_model_name}')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Residual Analysis for best model
residuals = y_test - best_y_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Residual distribution
axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('Residuals (Actual - Predicted)')
axes[0].set_ylabel('Frequency')
axes[0].set_title(f'Residual Distribution - {best_model_name}')

# Residual vs Predicted
axes[1].scatter(best_y_pred, residuals, alpha=0.6, edgecolor='black')
axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Predicted Prices')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Residuals vs Predicted Values')
axes[1].grid(True, alpha=0.3)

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
    plt.figure(figsize=(12, 6))
    sns.barplot(data=feature_importance_df, x='Importance', y='Feature',
                palette='viridis')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()

# For linear models
elif hasattr(results[best_model_name]['model'], 'coef_'):
    coefficients = results[best_model_name]['model'].coef_
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': coefficients
    }).sort_values('Coefficient', ascending=False)

    print("Feature Coefficients from Best Model:")
    print(coef_df.to_string(index=False))

    # Plot coefficients
    plt.figure(figsize=(12, 6))
    colors = ['red' if c < 0 else 'green' for c in coef_df['Coefficient']]
    plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.xlabel('Coefficient Value')
    plt.title(f'Feature Coefficients - {best_model_name}')
    plt.tight_layout()
    plt.show()

# Hyperparameter Tuning (for best model)
print("\n" + "="*60)
print("HYPERPARAMETER TUNING")
print("="*60)

if best_model_name == 'Random Forest':
    print("Performing hyperparameter tuning for Random Forest...")

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf_tuned = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(rf_tuned, param_grid, cv=5,
                               scoring='r2', n_jobs=-1, verbose=1)
    grid_search.fit(X_train_scaled, y_train)

    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")

    # Evaluate tuned model
    tuned_model = grid_search.best_estimator_
    y_test_pred_tuned = tuned_model.predict(X_test_scaled)
    test_r2_tuned = r2_score(y_test, y_test_pred_tuned)
    test_mse_tuned = mean_squared_error(y_test, y_test_pred_tuned)

    print(f"Tuned Model Test R²: {test_r2_tuned:.4f}")
    print(f"Tuned Model Test MSE: {test_mse_tuned:.4f}")
    print(
        f"Improvement in R²: {(test_r2_tuned - results[best_model_name]['test_r2']):.4f}")

# Model Deployment - Making Predictions
print("\n" + "="*60)
print("MAKING PREDICTIONS WITH THE MODEL")
print("="*60)

# Get best model
best_model = results[best_model_name]['model']

# Create sample data for prediction
sample_house = pd.DataFrame({
    'CRIM': [0.02731],      # Per capita crime rate
    'ZN': [0.0],           # Proportion of residential land zoned
    'INDUS': [7.07],       # Proportion of non-retail business acres
    'CHAS': [0],           # Charles River dummy variable
    'NOX': [0.469],        # Nitric oxides concentration
    'RM': [6.421],         # Average number of rooms
    'AGE': [78.9],         # Proportion of owner-occupied units
    'DIS': [4.9671],       # Weighted distances to employment centers
    'RAD': [2],            # Index of accessibility to radial highways
    'TAX': [242],          # Full-value property tax rate
    'PTRATIO': [17.8],     # Pupil-teacher ratio
    'B': [396.9],          # Black population proportion
    'LSTAT': [9.14]        # Lower status population percentage
})

print("Sample House Features:")
print(sample_house.T)

# Scale features and predict
sample_scaled = scaler.transform(sample_house)
predicted_price = best_model.predict(sample_scaled)[0]

print(f"\nPredicted House Price: ${predicted_price*1000:,.2f}")
print(f"Predicted Median Value: ${predicted_price:,.2f}K")

# Show predictions on test set
predictions_df = pd.DataFrame({
    'Actual_Price': y_test.values,
    'Predicted_Price': best_y_pred,
    'Difference': y_test.values - best_y_pred,
    'Percentage_Error': ((y_test.values - best_y_pred) / y_test.values * 100)
}).round(2)

print("\nSample Test Set Predictions:")
print(predictions_df.head(10))

# Calculate overall prediction statistics
mean_abs_error = np.mean(np.abs(predictions_df['Difference']))
mean_percentage_error = np.mean(np.abs(predictions_df['Percentage_Error']))
within_10_percent = np.sum(
    np.abs(predictions_df['Percentage_Error']) <= 10) / len(predictions_df) * 100

print(f"\nPrediction Statistics:")
print(f"  Mean Absolute Error: ${mean_abs_error*1000:,.2f}")
print(f"  Mean Absolute Percentage Error: {mean_percentage_error:.2f}%")
print(f"  Predictions within 10% error: {within_10_percent:.2f}%")

print("\n" + "="*60)
print("REGRESSION TASK COMPLETED SUCCESSFULLY!")
print("="*60)
