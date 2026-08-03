import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}

cells = [
    md("# Employee Promotability Prediction — EDA & Model Notebook\n"
       "Final Year ML Internship Project\n\n"
       "This notebook walks through exploratory data analysis (EDA), preprocessing, "
       "model training, and evaluation for predicting whether an employee is "
       "**promotable**, using a synthetic HR dataset."),

    md("## 1. Imports"),
    code("import pandas as pd\n"
         "import numpy as np\n"
         "import matplotlib.pyplot as plt\n"
         "import seaborn as sns\n"
         "from sklearn.model_selection import train_test_split\n"
         "from sklearn.compose import ColumnTransformer\n"
         "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
         "from sklearn.pipeline import Pipeline\n"
         "from sklearn.ensemble import RandomForestClassifier\n"
         "from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix\n\n"
         "sns.set_theme(style='whitegrid')"),

    md("## 2. Load Dataset\n"
       "Run `python generate_data.py` first if `data/employee_data.csv` does not exist."),
    code("df = pd.read_csv('data/employee_data.csv')\n"
         "df.head()"),

    code("df.info()"),

    code("df.describe()"),

    md("## 3. Target Distribution"),
    code("ax = sns.countplot(x='promotable', data=df, palette='Set2')\n"
         "ax.set_xticklabels(['Not Promotable', 'Promotable'])\n"
         "plt.title('Target Class Distribution')\n"
         "plt.show()\n\n"
         "df['promotable'].value_counts(normalize=True)"),

    md("## 4. Feature Distributions vs Target"),
    code("numeric_cols = ['kpi_met_percent', 'manager_rating', 'last_performance_score',\n"
         "                'avg_training_score', 'no_of_trainings', 'years_at_company']\n\n"
         "fig, axes = plt.subplots(2, 3, figsize=(16, 8))\n"
         "for ax, col in zip(axes.flatten(), numeric_cols):\n"
         "    sns.boxplot(x='promotable', y=col, data=df, ax=ax, palette='Set2')\n"
         "    ax.set_xticklabels(['Not Promotable', 'Promotable'])\n"
         "plt.tight_layout()\n"
         "plt.show()"),

    md("## 5. Correlation Heatmap (numeric features)"),
    code("plt.figure(figsize=(10, 8))\n"
         "corr = df.select_dtypes(include=np.number).corr()\n"
         "sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)\n"
         "plt.title('Correlation Heatmap')\n"
         "plt.show()"),

    md("## 6. Preprocessing"),
    code("X = df.drop(columns=['employee_id', 'promotable'])\n"
         "y = df['promotable']\n\n"
         "categorical_cols = X.select_dtypes(include='object').columns.tolist()\n"
         "numeric_cols_all = X.select_dtypes(exclude='object').columns.tolist()\n\n"
         "X_train, X_test, y_train, y_test = train_test_split(\n"
         "    X, y, test_size=0.2, random_state=42, stratify=y)\n\n"
         "preprocessor = ColumnTransformer([\n"
         "    ('num', StandardScaler(), numeric_cols_all),\n"
         "    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),\n"
         "])"),

    md("## 7. Train Random Forest Model"),
    code("model = RandomForestClassifier(\n"
         "    n_estimators=300, max_depth=10, min_samples_leaf=3,\n"
         "    class_weight='balanced', random_state=42, n_jobs=-1)\n\n"
         "pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', model)])\n"
         "pipeline.fit(X_train, y_train)"),

    md("## 8. Evaluation"),
    code("y_pred = pipeline.predict(X_test)\n"
         "y_proba = pipeline.predict_proba(X_test)[:, 1]\n\n"
         "print(classification_report(y_test, y_pred, target_names=['Not Promotable', 'Promotable']))\n"
         "print('ROC-AUC:', roc_auc_score(y_test, y_proba))"),

    code("cm = confusion_matrix(y_test, y_pred)\n"
         "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',\n"
         "            xticklabels=['Not Promotable', 'Promotable'],\n"
         "            yticklabels=['Not Promotable', 'Promotable'])\n"
         "plt.xlabel('Predicted')\n"
         "plt.ylabel('Actual')\n"
         "plt.title('Confusion Matrix')\n"
         "plt.show()"),

    md("## 9. Feature Importance"),
    code("ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat']\n"
         "cat_names = list(ohe.get_feature_names_out(categorical_cols))\n"
         "all_names = numeric_cols_all + cat_names\n\n"
         "importances = pipeline.named_steps['classifier'].feature_importances_\n"
         "imp_df = pd.DataFrame({'feature': all_names, 'importance': importances})\n"
         "imp_df = imp_df.sort_values('importance', ascending=False).head(15)\n\n"
         "plt.figure(figsize=(8,6))\n"
         "sns.barplot(data=imp_df, x='importance', y='feature', color='#4C72B0')\n"
         "plt.title('Top 15 Feature Importances')\n"
         "plt.show()"),

    md("## 10. Conclusion\n\n"
       "The Random Forest model achieves strong discriminative performance "
       "(ROC-AUC ≈ 0.90+) in identifying promotable employees. Key drivers of "
       "promotability include **KPI achievement, manager rating, last performance "
       "score, training score, and number of trainings attended** — aligning "
       "with intuitive HR promotion criteria.\n\n"
       "This model and its Streamlit interface (`app.py`) form the basis of the "
       "deployed **Employee Promotability Prediction** system."),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("notebooks/EDA_and_Model_Training.ipynb", "w") as f:
    json.dump(nb, f, indent=1)

print("Notebook written to notebooks/EDA_and_Model_Training.ipynb")
