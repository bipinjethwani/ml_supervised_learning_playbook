"""
Chefboost Demo - Decision Tree Algorithms
==========================================

Chefboost is a lightweight decision tree framework supporting:
- Classification: ID3, C4.5, CART, CHAID
- Regression: CART, Regression
- Ensemble: Random Forest, Gradient Boosting, Adaboost

GitHub: https://github.com/serengil/chefboost
"""

from chefboost import Chefboost as chef
import pandas as pd

# =============================================================================
# Example 1: Classic Golf Dataset (Classification)
# =============================================================================

# Dataset: Should we play golf based on weather conditions?
# Chefboost expects the target column named "Decision" as the last column
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 
                'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast',
                'Overcast', 'Rain'],
    'Temp.': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 
              'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 
                 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High',
                 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 
             'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong',
             'Weak', 'Strong'],
    'Decision': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 
                 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)

df = pd.DataFrame(data)
print("=" * 60)
print("Golf Dataset (Play or Not?)")
print("=" * 60)
print(df)
print()

# -----------------------------------------------------------------------------
# Train with ID3 (uses Entropy / Information Gain)
# -----------------------------------------------------------------------------
print("\n🌳 Training with ID3 algorithm (Entropy-based)")
config = {'algorithm': 'ID3'}
model = chef.fit(df.copy(), config=config)

# Make prediction
test_instance = df.iloc[0].drop('Decision')
prediction = chef.predict(model, test_instance)
print(f"Prediction for {test_instance.to_dict()}: {prediction}")

# -----------------------------------------------------------------------------
# Train with C4.5 (handles continuous attributes, uses gain ratio)
# -----------------------------------------------------------------------------
print("\n🌳 Training with C4.5 algorithm (Gain Ratio)")
config = {'algorithm': 'C4.5'}
model_c45 = chef.fit(df.copy(), config=config)

# -----------------------------------------------------------------------------
# Train with CART (uses Gini Index)
# -----------------------------------------------------------------------------
print("\n🌳 Training with CART algorithm (Gini Index)")
config = {'algorithm': 'CART'}
model_cart = chef.fit(df.copy(), config=config)

# =============================================================================
# Example 2: Regression (Predicting Continuous Values)
# =============================================================================

print("\n" + "=" * 60)
print("Regression Example - Predicting Hours of Play")
print("=" * 60)

regression_data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain',
                'Overcast', 'Sunny', 'Sunny', 'Rain'],
    'Temp.': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 
              'Cool', 'Mild', 'Cool', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal',
                 'Normal', 'High', 'Normal', 'Normal'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong',
             'Strong', 'Weak', 'Weak', 'Weak'],
    'Decision': [25, 30, 46, 45, 52, 23, 43, 35, 38, 46]  # Continuous target (must be named Decision)
}

df_reg = pd.DataFrame(regression_data)
print(df_reg)

print("\n🌳 Training Regression Tree")
config = {'algorithm': 'Regression'}
model_reg = chef.fit(df_reg.copy(), config=config)

# =============================================================================
# Example 3: Feature Importances & Model Info
# =============================================================================

print("\n" + "=" * 60)
print("Algorithm Quick Reference")
print("=" * 60)
print("""
┌──────────────┬────────────────┬──────────────────────────────┐
│ Algorithm    │ Split Metric   │ Best For                     │
├──────────────┼────────────────┼──────────────────────────────┤
│ ID3          │ Entropy        │ Categorical features only    │
│ C4.5         │ Gain Ratio     │ Handles continuous + missing │
│ CART         │ Gini Index     │ Binary splits, fast          │
│ CHAID        │ Chi-square     │ Statistical significance     │
│ Regression   │ Variance       │ Continuous target values     │
└──────────────┴────────────────┴──────────────────────────────┘

Ensemble Methods:
- Random Forest: Multiple trees with bagging
- Gradient Boosting: Sequential error correction  
- Adaboost: Weighted instance learning
""")

print("\n✅ Chefboost demo complete!")
