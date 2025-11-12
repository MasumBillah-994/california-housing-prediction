from sklearn.datasets import fetch_california_housing
import pandas as pd
import numpy as np

# Load the dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['PRICE'] = data.target  # This is what we want to predict!

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())california_house_price_ml

from sklearn.datasets import fetch_california_housing
import pandas as pd

# Load the dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['PRICE'] = data.target  # This is what we want to predict!

print("=== CALIFORNIA HOUSING DATASET ===")
print("Shape:", df.shape)
print("\nFeatures:", data.feature_names)
print("\nFirst 3 rows:")
print(df.head(3))

# 2. DATA EXPLORATION
print("\n" + "="*50)
print("DATA EXPLORATION")
print("="*50)

# Basic information about the dataset
print("Dataset Info:")
print(f"- Number of houses: {df.shape[0]}")
print(f"- Number of features: {df.shape[1] - 1}")  # minus the target column
print(f"- Target variable: 'PRICE' (median house price in $100,000s)")

# Check for missing values
print(f"\nMissing values in each column:")
print(df.isnull().sum())

# Distribution of house prices (our target)
print(f"\nHouse Price Statistics:")
print(f"- Average price: ${df['PRICE'].mean() * 100000:,.0f}")
print(f"- Minimum price: ${df['PRICE'].min() * 100000:,.0f}")
print(f"- Maximum price: ${df['PRICE'].max() * 100000:,.0f}")

# What features correlate most with price?
print(f"\nCorrelation with Price (most influential features):")
correlation_with_price = df.corr()['PRICE'].sort_values(ascending=False)
print(correlation_with_price)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 3. PREPARE DATA FOR MODELING
print("\n" + "="*50)
print("PREPARING FOR MACHINE LEARNING")
print("="*50)

# Define features (X) and target (y)
X = df.drop('PRICE', axis=1)  # All columns except PRICE
y = df['PRICE']  # What we want to predict

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} houses")
print(f"Testing set: {X_test.shape[0]} houses")

# 4. TRAIN THE MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# 5. MAKE PREDICTIONS
y_pred = model.predict(X_test)

# 6. EVALUATE THE MODEL
print("\n📊 MODEL PERFORMANCE:")
print(f"Mean Absolute Error: ${mean_absolute_error(y_test, y_pred) * 100000:,.0f}")
print(f"Mean Squared Error: ${mean_squared_error(y_test, y_pred) * 100000:,.0f}") 
print(f"R² Score: {r2_score(y_test, y_pred):.3f}")

# What R² means: 0.6 means 60% of price variation is explained by our features


from sklearn.ensemble import RandomForestRegressor

# Try Random Forest model
print("\n" + "="*50)
print("TRYING RANDOM FOREST MODEL")
print("="*50)

rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_rf = rf_model.predict(X_test)

# Evaluate
print("📊 RANDOM FOREST PERFORMANCE:")
print(f"Mean Absolute Error: ${mean_absolute_error(y_test, y_pred_rf) * 100000:,.0f}")
print(f"R² Score: {r2_score(y_test, y_pred_rf):.3f}")

# Compare both models
print(f"\n🔍 MODEL COMPARISON:")
print(f"Linear Regression R²: {0.576:.3f}")
print(f"Random Forest R²: {r2_score(y_test, y_pred_rf):.3f}")

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🏠 MOST IMPORTANT FEATURES FOR HOUSE PRICES:")
print(feature_importance)

# Feature Importance Analysis
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🏠 WHAT DRIVES CALIFORNIA HOUSING PRICES?")
print(feature_importance)

# Let's see the actual price predictions vs reality
print("\n🔍 SAMPLE PREDICTIONS VS ACTUAL PRICES:")
results = pd.DataFrame({
    'Actual_Price': y_test.values * 100000,
    'Predicted_Price': y_pred_rf * 100000
}, index=y_test.index)

# Format as dollars
results['Actual_Price'] = results['Actual_Price'].apply(lambda x: f"${x:,.0f}")
results['Predicted_Price'] = results['Predicted_Price'].apply(lambda x: f"${x:,.0f}")

print(results.head(10))


# Create a detailed results table
results = pd.DataFrame({
    'Actual_Price': y_test.values * 100000,
    'Predicted_Price': y_pred_rf * 100000,
    'Absolute_Error': np.abs(y_test.values - y_pred_rf) * 100000,
    'Percentage_Error': (np.abs(y_test.values - y_pred_rf) / y_test.values) * 100
})

# Sort by worst predictions first to see where model struggles
results = results.sort_values('Percentage_Error', ascending=False)

print("🔍 INDIVIDUAL PREDICTION ACCURACY:")
print(results.head(10))  # Show 10 worst predictions

print(f"\n📊 ACCURACY SUMMARY:")
print(f"Average Error: ${results['Absolute_Error'].mean():,.0f}")
print(f"Median Error: ${results['Absolute_Error'].median():,.0f}")
print(f"90% of predictions within: ${results['Absolute_Error'].quantile(0.9):,.0f}")


# FEATURE IMPORTANCE ANALYSIS
print("\n" + "="*50)
print("WHAT DRIVES CALIFORNIA HOUSING PRICES?")
print("="*50)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance)

# Let's see what the top features actually mean
print("\n🔍 TOP FEATURES EXPLAINED:")
top_features = feature_importance.head(3)
for _, row in top_features.iterrows():
    feature = row['feature']
    importance = row['importance']
    print(f"- {feature}: {importance:.01%} importance")

