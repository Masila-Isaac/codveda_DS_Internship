# eda_analysis.py - COMPLETE CORRECTED VERSION
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. LOAD CLEANED DATA
print("📊 EXPLORATORY DATA ANALYSIS - BOOKS DATASET")
print("-" * 60)

# Load the cleaned data - IMPORTANT: Make sure this path is correct
df = pd.read_csv('../Task 2 - Data Cleaning/books_cleaned.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

# BASIC STATISTICS
print("📈 BASIC STATISTICS")
print("-" * 40)

# Summary statistics for numerical columns
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    print("Numerical Columns Summary:")
    print(df[numeric_cols].describe().round(2))
else:
    print("No numerical columns found!")

# For categorical columns (if any)
categorical_cols = df.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print(f"\nCategorical Columns ({len(categorical_cols)}):")
    for col in categorical_cols:
        if col != 'Title':  # Skip title as it has many unique values
            print(f"\n{col}:")
            print(df[col].value_counts().head())
else:
    print("\nNo categorical columns found!")


# UNIVARIATE ANALYSIS - DISTRIBUTIONS
print("📊 UNIVARIATE ANALYSIS (Distributions)")
print("-" * 40)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Price distribution - WITH ERROR HANDLING
if 'Price' in df.columns and df['Price'].notna().any() and df['Price'].notna().sum() > 0:
    valid_prices = df['Price'].dropna()
    axes[0].hist(valid_prices, bins=30, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Price (£)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Book Prices')
    price_mean = valid_prices.mean()
    axes[0].axvline(price_mean, color='red', linestyle='--',
                    label=f"Mean: £{price_mean:.2f}")
    axes[0].legend()
else:
    axes[0].text(0.5, 0.5, 'No price data available',
                 ha='center', va='center', transform=axes[0].transAxes)
    axes[0].set_title('Price Distribution (No Data)')
    axes[0].set_xlabel('Price (£)')
    axes[0].set_ylabel('Frequency')

# Rating distribution
if 'Rating' in df.columns and df['Rating'].notna().any():
    rating_counts = df['Rating'].value_counts().sort_index()
    axes[1].bar(rating_counts.index, rating_counts.values,
                color='skyblue', edgecolor='black')
    axes[1].set_xlabel('Rating (1-5)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Distribution of Book Ratings')
    for i, v in enumerate(rating_counts.values):
        axes[1].text(rating_counts.index[i], v + 5, str(v), ha='center')
else:
    axes[1].text(0.5, 0.5, 'No rating data available',
                 ha='center', va='center', transform=axes[1].transAxes)
    axes[1].set_title('Rating Distribution (No Data)')
    axes[1].set_xlabel('Rating')
    axes[1].set_ylabel('Count')

# Stock availability
if 'In_Stock' in df.columns and df['In_Stock'].notna().any():
    stock_counts = df['In_Stock'].value_counts()
    labels = ['Out of Stock', 'In Stock'] if len(
        stock_counts) == 2 else ['Unknown']
    colors = ['lightcoral', 'lightgreen'] if len(
        stock_counts) == 2 else ['gray']
    axes[2].pie(stock_counts.values, labels=labels,
                autopct='%1.1f%%', colors=colors)
    axes[2].set_title('Book Availability')
else:
    axes[2].text(0.5, 0.5, 'No stock data available',
                 ha='center', va='center', transform=axes[2].transAxes)
    axes[2].set_title('Availability (No Data)')

plt.tight_layout()
plt.savefig('distributions.png', dpi=150, bbox_inches='tight')
plt.show()

print("✅ Saved distributions.png")

# BIVARIATE ANALYSIS - RELATIONSHIPS
print("🔗 BIVARIATE ANALYSIS (Relationships)")
print("-" * 40)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Price vs Rating - WITH ERROR HANDLING
if all(col in df.columns for col in ['Price', 'Rating']) and \
   df['Price'].notna().any() and df['Rating'].notna().any():

    # Filter out rows with NaN in either column
    valid_data = df[['Price', 'Rating']].dropna()

    if len(valid_data) > 0:
        sns.boxplot(x='Rating', y='Price', data=valid_data, ax=axes[0])
        axes[0].set_xlabel('Rating (1-5)')
        axes[0].set_ylabel('Price (£)')
        axes[0].set_title('Price Distribution by Rating')

        # Average price by rating
        avg_price_by_rating = valid_data.groupby('Rating')['Price'].mean()
        print("\nAverage Price by Rating:")
        for rating, avg_price in avg_price_by_rating.items():
            print(f"  Rating {rating}: £{avg_price:.2f}")
    else:
        axes[0].text(0.5, 0.5, 'No valid data for analysis',
                     ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('Price vs Rating (No Data)')
else:
    axes[0].text(0.5, 0.5, 'Missing Price or Rating data',
                 ha='center', va='center', transform=axes[0].transAxes)
    axes[0].set_title('Price vs Rating (No Data)')

# Price distribution by stock availability
if all(col in df.columns for col in ['Price', 'In_Stock']) and \
   df['Price'].notna().any() and df['In_Stock'].notna().any():

    valid_data = df[['Price', 'In_Stock']].dropna()

    if len(valid_data) > 0:
        sns.boxplot(x='In_Stock', y='Price', data=valid_data, ax=axes[1])
        axes[1].set_xlabel('In Stock (1=Yes, 0=No)')
        axes[1].set_ylabel('Price (£)')
        axes[1].set_title('Price by Stock Availability')
        axes[1].set_xticklabels(['Out of Stock', 'In Stock'])
    else:
        axes[1].text(0.5, 0.5, 'No valid data for analysis',
                     ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Price vs Stock (No Data)')
else:
    axes[1].text(0.5, 0.5, 'Missing Price or Stock data',
                 ha='center', va='center', transform=axes[1].transAxes)
    axes[1].set_title('Price vs Stock (No Data)')

plt.tight_layout()
plt.savefig('relationships.png', dpi=150, bbox_inches='tight')
plt.show()

print("✅ Saved relationships.png")

# CORRELATION ANALYSIS
print("📐 CORRELATION ANALYSIS")
print("-" * 40)

# Calculate correlation matrix - only if we have numeric columns
if len(numeric_cols) > 0 and df[numeric_cols].notna().any().any():
    # Drop columns that are all NaN
    valid_numeric_cols = [col for col in numeric_cols if df[col].notna().any()]

    if len(valid_numeric_cols) > 1:
        corr_matrix = df[valid_numeric_cols].corr()
        print("Correlation Matrix:")
        print(corr_matrix.round(3))

        # Visualize correlation matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ Saved correlation_matrix.png")
    else:
        print("Not enough numeric columns for correlation analysis")
        corr_matrix = pd.DataFrame()  # Empty dataframe
else:
    print("No valid numeric data for correlation analysis")
    corr_matrix = pd.DataFrame()  # Empty dataframe

#  KEY INSIGHTS
print("💡 KEY INSIGHTS FROM EDA")
print("-" * 40)

insights = []

# Insight 1: Basic info
insights.append(
    f"1. Dataset contains {len(df)} books with {df.shape[1]} features")

# Insight 2: Price info
if 'Price' in df.columns and df['Price'].notna().any():
    valid_prices = df['Price'].dropna()
    insights.append(
        f"2. Price range: £{valid_prices.min():.2f} to £{valid_prices.max():.2f} (Mean: £{valid_prices.mean():.2f})")
else:
    insights.append("2. Price data: Not available or all NaN")

# Insight 3: Rating info
if 'Rating' in df.columns and df['Rating'].notna().any():
    mode_rating = df['Rating'].mode()
    if len(mode_rating) > 0:
        insights.append(
            f"3. Most common rating: {mode_rating.values[0]} stars")
    else:
        insights.append("3. Most common rating: Not available")
else:
    insights.append("3. Rating data: Not available")

# Insight 4: Stock info
if 'In_Stock' in df.columns and df['In_Stock'].notna().any():
    in_stock_count = df['In_Stock'].sum()
    in_stock_percent = (in_stock_count / len(df)) * 100
    insights.append(
        f"4. Books in stock: {int(in_stock_count)} ({in_stock_percent:.1f}%)")
else:
    insights.append("4. Stock data: Not available")

# Insight 5: Correlation
if not corr_matrix.empty and 'Price' in corr_matrix.columns and 'Rating' in corr_matrix.index:
    corr_value = corr_matrix.loc['Price',
                                 'Rating'] if 'Price' in corr_matrix.columns and 'Rating' in corr_matrix.index else 0
    if abs(corr_value) > 0.3:
        insights.append(
            f"5. Strongest correlation: Price vs Rating ({corr_value:.3f})")
    else:
        insights.append(
            "5. No strong correlations found between numeric features")
else:
    insights.append("5. Correlation analysis: Not enough data")

for insight in insights:
    print(f"   {insight}")

# SAVE EDA REPORT
print("📝 SAVING EDA REPORT")
print("-" * 40)

with open('eda_report.txt', 'w', encoding='utf-8') as f:
    f.write("EXPLORATORY DATA ANALYSIS REPORT - BOOKS DATASET\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Dataset Information:\n")
    f.write(f"- Total books: {len(df)}\n")
    f.write(f"- Features: {df.shape[1]}\n")
    f.write(f"- Columns: {list(df.columns)}\n\n")

    if len(numeric_cols) > 0:
        f.write("Summary Statistics:\n")
        f.write(df[numeric_cols].describe().round(2).to_string())
        f.write("\n\n")

    if not corr_matrix.empty:
        f.write("Correlation Matrix:\n")
        f.write(corr_matrix.round(3).to_string())
        f.write("\n\n")

    f.write("Key Insights:\n")
    for insight in insights:
        f.write(f"- {insight}\n")

    # Add data quality info
    f.write("\n\nDATA QUALITY CHECK:\n")
    f.write("-" * 30 + "\n")
    f.write(f"Total rows: {len(df)}\n")

    for col in df.columns:
        null_count = df[col].isna().sum()
        null_percent = (null_count / len(df)) * 100
        f.write(f"{col}: {null_count} null values ({null_percent:.1f}%)\n")

print("✅ EDA complete! Files created:")
print("   • distributions.png - Visualizations of distributions")
print("   • relationships.png - Price vs Rating/Stock relationships")
if not corr_matrix.empty:
    print("   • correlation_matrix.png - Correlation heatmap")
print("   • eda_report.txt - Detailed analysis report")
