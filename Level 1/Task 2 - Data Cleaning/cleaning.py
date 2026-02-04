from turtle import pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# LOADING DATA
df = pd.read_csv('../Task 1 - Web Scraping/books_Scrapped.csv')
print(f"   Original shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")
print(df.head())

print("\n" + "="*60)

# INITIAL ASSESSMENT
print("🔍 Initial Data Assessment:")
print("-" * 40)

# checking data types
print("1. Data Types:")
print(df.dtypes)

# Checking for missing values
print("\n2. Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "   No missing values found!")

# Checkinng for duplicates
print(f"\n3. Duplicate Rows: {df.duplicated().sum()}")

print("\n" + "="*60)

# CLEAN SPECIFIC COLUMNS
print("🧹 Cleaning Data...")
print("-" * 40)

# Removing £ and convert to float
if 'Price' in df.columns:
    print("1. Cleaning 'Price' column...")
    df['Price'] = df['Price'].str.replace('£', '', regex=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    print(f"   Converted to numeric. Sample: {df['Price'].head(3).tolist()}")

# One→1, Two→2, etc.
if 'Rating' in df.columns:
    print("\n2. Cleaning 'Rating' column...")
    rating_map = {'One': 1, 'Two': 2, 'Three': 3, 'Four': 4, 'Five': 5}
    df['Rating'] = df['Rating'].map(rating_map)
    print(f"   Mapped to numbers. Sample: {df['Rating'].head(3).tolist()}")

# 1 'In stock', 0 otherwise
if 'Availability' in df.columns:
    print("\n3. Cleaning 'Availability' column...")
    df['In_Stock'] = df['Availability'].apply(
        lambda x: 1 if 'In stock' in str(x) else 0)
    print(f"   Created binary 'In_Stock' column.")
    # Optionally drop the original column
    # df = df.drop('Availability', axis=1)

print("\n" + "="*60)

# HANDLING  MISSING DATA (if any)
print("🔄 Handling Missing Data (if needed)...")
print("-" * 40)

numeric_cols = df.select_dtypes(include=[np.number]).columns

if df.isnull().sum().any():
    print("Missing values detected:")
    print(df.isnull().sum())

    # FiLLING the numeric columns with median
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"   Filled '{col}' with median: {median_val:.2f}")
else:
    print("   No missing values to handle.")

print("\n" + "="*60)

# OUTLIER DETECTION
print("📊 Detecting Outliers...")
print("-" * 40)

outliers_report = {}
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outliers_report[col] = len(outliers)

    if len(outliers) > 0:
        print(f"   '{col}': {len(outliers)} outliers detected "
              f"(bounds: [{lower_bound:.2f}, {upper_bound:.2f}])")

if not any(outliers_report.values()):
    print("   No outliers detected using IQR method.")

print("\n" + "="*60)

# ENCODING & SCALING
print("⚙️ Feature Encoding & Scaling...")
print("-" * 40)

# If there were categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print(f"Categorical columns to encode: {list(categorical_cols)}")

    # For 'Title' - we might not want to encode it for analysis
    # For 'Availability' - we already created a binary version
    # Label encode if needed for other categorical columns
    for col in categorical_cols:
        if col not in ['Title', 'Availability']:  # Skip these
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col])
            print(f"   Label encoded '{col}' -> '{col}_encoded'")

# Scaling numerical features
print("\nScaling numerical features...")
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[numeric_cols])
df_scaled = pd.DataFrame(scaled_features, columns=[
                         f'{col}_scaled' for col in numeric_cols])

# Combining the  scaled features with original dataframe
df_combined = pd.concat([df, df_scaled], axis=1)

print("\n" + "="*60)

# FINAL RESULTS & SAVING
print("💾 Saving Cleaned Data...")
print("-" * 40)

cleaned_file = 'books_cleaned.csv'
df.to_csv(cleaned_file, index=False)
print(f"1. Saved fully cleaned data to: {cleaned_file}")

# Save scaled version
scaled_file = 'books_scaled.csv'
df_combined.to_csv(scaled_file, index=False)
print(f"2. Saved scaled version to: {scaled_file}")

# Save a sample for inspection
sample_file = 'books_sample.csv'
df.head(20).to_csv(sample_file, index=False)
print(f"3. Saved 20-row sample to: {sample_file}")

print("\n" + "="*60)

# FINAL SUMMARY
print("✅ DATA CLEANING COMPLETE!")
print("=" * 60)
print(f"📊 Final Dataset Shape: {df.shape}")
print(f"🔢 Data Types:")
print(df.dtypes)
print(f"\n📈 Summary Statistics:")
print(df[numeric_cols].describe().round(2))
print(f"\n💾 Files Created:")
print(f"   • {cleaned_file} - Main cleaned dataset")
print(f"   • {scaled_file} - With scaled features")
print(f"   • {sample_file} - Small sample for review")
