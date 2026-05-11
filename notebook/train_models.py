import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
import joblib
import os

print("🚀 Initiating Advanced E-Commerce AI Pipeline V3 (With Dynamic LTV)...")

# ==========================================
# 1. LOGICAL DATASET GENERATION
# ==========================================
np.random.seed(42)
n_samples = 15000

age = np.random.randint(18, 70, n_samples)
gender = np.random.choice(['Male', 'Female'], n_samples)
days_since = np.random.randint(1, 365, n_samples)
orders = np.random.randint(1, 50, n_samples)
tickets = np.random.randint(0, 20, n_samples)
satisfaction = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.15, 0.15, 0.2, 0.3, 0.2])

# SMART LOGIC 1: CHURN PROBABILITY
churn_prob = (tickets * 0.05) + ((5 - satisfaction) * 0.1) + (days_since * 0.002)
churn = (churn_prob + np.random.normal(0, 0.1, n_samples) > 0.7).astype(int)

# SMART LOGIC 2: DYNAMIC LTV (Spend is now linked to Total Orders)
# Assuming average order value is randomly between $40 and $150
avg_order_value = np.random.uniform(40, 150, n_samples)
spend = (orders * avg_order_value) + np.random.normal(0, 50, n_samples)
spend = np.clip(spend, 10, 10000) # Ensuring values stay realistic

df = pd.DataFrame({'Customer_Age': age, 'Gender': gender, 'Days_Since_Last_Order': days_since,
                   'Total_Orders': orders, 'Total_Spend': spend, 'Support_Tickets': tickets,
                   'Satisfaction_Score': satisfaction, 'Churn': churn})

df.loc[np.random.choice(df.index, 100), 'Customer_Age'] = np.nan

data_path = '../data/ecommerce_data.csv' if os.path.exists('../data') else 'ecommerce_data.csv'
df.to_csv(data_path, index=False)
print("✅ 15,000 Row Logical Dataset Generated!")

# ==========================================
# 2. PRE-PROCESSING & BALANCING
# ==========================================
df['Customer_Age'] = df['Customer_Age'].fillna(df['Customer_Age'].median())
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

X = df[['Customer_Age', 'Gender', 'Days_Since_Last_Order', 'Total_Orders', 'Support_Tickets', 'Satisfaction_Score']]
y_churn = df['Churn']
y_spend = df['Total_Spend']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

smote = SMOTE(random_state=42)
X_balanced, y_churn_balanced = smote.fit_resample(X_scaled, y_churn)

# ==========================================
# 3. TRAINING ENTERPRISE MODELS
# ==========================================
churn_model = RandomForestClassifier(n_estimators=40, max_depth=10, random_state=42)
churn_model.fit(X_balanced, y_churn_balanced)

spend_model = RandomForestRegressor(n_estimators=40, max_depth=10, random_state=42)
spend_model.fit(X_scaled, y_spend)

segment_model = KMeans(n_clusters=3, random_state=42)
segment_model.fit(X_scaled)

model_dir = '../model/' if os.path.exists('../model') else 'model/'
joblib.dump(churn_model, f'{model_dir}churn_model.pkl')
joblib.dump(spend_model, f'{model_dir}spend_model.pkl')
joblib.dump(segment_model, f'{model_dir}segment_model.pkl')
joblib.dump(scaler, f'{model_dir}scaler.pkl')

print("🎉 All Enterprise Models Trained! Spend Logic is now 100% Dynamic.")