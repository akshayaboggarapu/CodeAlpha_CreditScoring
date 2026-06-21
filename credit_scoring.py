# ============================================================
# TASK 1: CREDIT SCORING MODEL — CodeAlpha Internship
# ============================================================

# STEP 1: Import all libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

print("All libraries imported successfully!")

# ============================================================

df = pd.read_csv('UCI_Credit_Card.csv')

# Basic info
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Target Distribution ---")
print(df['default.payment.next.month'].value_counts())
print(f"\nDefault rate: {df['default.payment.next.month'].mean()*100:.1f}%")

# ============================================================
# STEP 3: Exploratory Data Analysis (EDA)
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Credit Scoring — Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: Target distribution
axes[0, 0].bar(['No Default (0)', 'Default (1)'],
               df['default.payment.next.month'].value_counts().values,
               color=['#2196F3', '#F44336'], edgecolor='white')
axes[0, 0].set_title('Target Variable Distribution')
axes[0, 0].set_ylabel('Count')
for i, v in enumerate(df['default.payment.next.month'].value_counts().values):
    axes[0, 0].text(i, v + 100, str(v), ha='center', fontweight='bold')

# Plot 2: Age distribution by default
df[df['default.payment.next.month'] == 0]['AGE'].hist(ax=axes[0, 1], alpha=0.7, label='No Default', color='#2196F3', bins=30)
df[df['default.payment.next.month'] == 1]['AGE'].hist(ax=axes[0, 1], alpha=0.7, label='Default', color='#F44336', bins=30)
axes[0, 1].set_title('Age Distribution by Default Status')
axes[0, 1].set_xlabel('Age')
axes[0, 1].legend()

# Plot 3: Credit limit vs default
df.boxplot(column='LIMIT_BAL', by='default.payment.next.month', ax=axes[1, 0])
axes[1, 0].set_title('Credit Limit by Default Status')
axes[1, 0].set_xlabel('Default (0=No, 1=Yes)')
axes[1, 0].set_ylabel('Credit Limit (NT$)')
plt.sca(axes[1, 0])
plt.xticks([1, 2], ['No Default', 'Default'])

# Plot 4: Correlation heatmap (top features)
corr_cols = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'BILL_AMT1', 'PAY_AMT1', 'default.payment.next.month']
corr_matrix = df[corr_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 1], center=0)
axes[1, 1].set_title('Feature Correlation Heatmap')

plt.tight_layout()
plt.savefig('eda_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA plot saved as eda_analysis.png")

# ============================================================
# STEP 4: Feature Engineering & Preprocessing
# ============================================================

# Drop ID column (useless for prediction)
df = df.drop('ID', axis=1)

# Separate features and target
X = df.drop('default.payment.next.month', axis=1)
y = df['default.payment.next.month']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Train-test split (80% train, 20% test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Feature scaling (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nData preprocessing complete!")

# ============================================================
# STEP 5: Train 3 Models
# ============================================================

print("\n--- Training Models ---")

# Model 1: Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
print("Logistic Regression: Trained")

# Model 2: Decision Tree
dt = DecisionTreeClassifier(max_depth=6, random_state=42)
dt.fit(X_train, y_train)
print("Decision Tree: Trained")

# Model 3: Random Forest (best model)
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print("Random Forest: Trained")

# ============================================================
# STEP 6: Evaluate All Models — Professional Metrics
# ============================================================

models = {
    'Logistic Regression': (lr, X_test_scaled),
    'Decision Tree': (dt, X_test),
    'Random Forest': (rf, X_test)
}

results = {}
for name, (model, X_eval) in models.items():
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    results[name] = {'accuracy': acc, 'roc_auc': roc, 'y_pred': y_pred, 'y_prob': y_prob}
    print(f"\n{'='*40}")
    print(f"{name}")
    print(f"  Accuracy : {acc:.4f} ({acc*100:.1f}%)")
    print(f"  ROC-AUC  : {roc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))

# ============================================================
# STEP 7: Professional Evaluation Plots
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Evaluation — Credit Scoring', fontsize=16, fontweight='bold')

colors = ['#2196F3', '#FF9800', '#4CAF50']
model_names = list(models.keys())

# Plot 1: Confusion Matrix for best model (Random Forest)
cm = confusion_matrix(y_test, results['Random Forest']['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No Default', 'Default'],
            yticklabels=['No Default', 'Default'])
axes[0].set_title('Confusion Matrix — Random Forest')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Plot 2: ROC Curves for all 3 models
for i, (name, (model, X_eval)) in enumerate(models.items()):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
    auc = results[name]['roc_auc']
    axes[1].plot(fpr, tpr, color=colors[i], linewidth=2,
                 label=f"{name} (AUC = {auc:.3f})")
axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curves — All Models')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

# Plot 3: Model Comparison Bar Chart
acc_scores = [results[n]['accuracy'] for n in model_names]
auc_scores = [results[n]['roc_auc'] for n in model_names]
x = np.arange(len(model_names))
width = 0.35
axes[2].bar(x - width/2, acc_scores, width, label='Accuracy', color='#2196F3', alpha=0.8)
axes[2].bar(x + width/2, auc_scores, width, label='ROC-AUC', color='#4CAF50', alpha=0.8)
axes[2].set_xticks(x)
axes[2].set_xticklabels(['Log. Reg.', 'Dec. Tree', 'Rnd. Forest'], rotation=10)
axes[2].set_ylim(0.6, 1.0)
axes[2].set_title('Model Comparison')
axes[2].legend()
axes[2].set_ylabel('Score')
for i, (a, r) in enumerate(zip(acc_scores, auc_scores)):
    axes[2].text(i - width/2, a + 0.005, f'{a:.3f}', ha='center', fontsize=9)
    axes[2].text(i + width/2, r + 0.005, f'{r:.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
print("Evaluation plot saved as model_evaluation.png")

# ============================================================
# STEP 8: Feature Importance (Random Forest)
# ============================================================

importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.nlargest(15)

plt.figure(figsize=(10, 6))
colors_fi = ['#F44336' if i < 5 else '#2196F3' for i in range(len(top_features))]
top_features.plot(kind='barh', color=colors_fi[::-1])
plt.title('Top 15 Feature Importances — Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Feature importance plot saved as feature_importance.png")

# ============================================================
# STEP 9: Save Best Model & Scaler
# ============================================================

joblib.dump(rf, 'credit_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')
print("\nModel saved as credit_model.pkl")
print("Scaler saved as scaler.pkl")
print("\nTask 1 Complete!")
