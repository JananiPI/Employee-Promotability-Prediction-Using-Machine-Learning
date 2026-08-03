# 🏆 Employee Promotability Prediction

A machine-learning system that predicts whether an employee is **promotable**
based on performance, training, KPI, attendance, and tenure data. Built as a
final-year ML internship project, complete with EDA, a trained model, and a
live interactive web app.

- **Model:** Random Forest Classifier (scikit-learn)
- **Dataset:** Synthetic HR dataset (4,000 employee records, safe to publish)
- **Test performance:** ~86.6% accuracy, ROC-AUC ~0.91
- **Web app:** Streamlit (form-based single prediction + CSV batch prediction)

---

## 📁 Project Structure

```
promotability-predictor/
├── app.py                      # Streamlit web app
├── generate_data.py            # Generates the synthetic dataset
├── train_model.py              # Trains & evaluates the model
├── build_notebook.py           # (optional) regenerates the EDA notebook
├── requirements.txt
├── README.md
├── data/
│   └── employee_data.csv       # Generated dataset
├── model/
│   ├── promotability_model.pkl # Trained sklearn Pipeline
│   ├── column_meta.json        # Feature metadata (used by the app)
│   ├── metrics.json            # Saved evaluation metrics
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── notebooks/
    └── EDA_and_Model_Training.ipynb   # Full EDA + training walkthrough
```

---

## 🧠 How it works

1. **`generate_data.py`** creates a synthetic dataset of 4,000 employees with
   realistic HR features (KPI %, manager rating, trainings, attendance,
   tenure, etc.). The `promotable` label is generated from a weighted,
   noise-added formula so it correlates sensibly with performance signals —
   mimicking how real promotion decisions are made.
2. **`train_model.py`** builds an sklearn `Pipeline` (StandardScaler +
   OneHotEncoder → RandomForestClassifier), trains it, evaluates it
   (accuracy, precision, recall, F1, ROC-AUC, confusion matrix, feature
   importance), and saves everything to `model/`.
3. **`app.py`** is a Streamlit app that loads the saved model and lets a user
   either fill in a single employee's details for an instant prediction, or
   upload a CSV to score many employees at once.

---

## ▶️ Run it locally

```bash
# 1. Clone / open the project folder, then create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset and train the model (artifacts already included,
#    but re-run these if you want to regenerate them)
python generate_data.py
python train_model.py

# 4. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 🚀 Deploy for FREE — Streamlit Community Cloud (recommended)

Streamlit Community Cloud gives you a free, public URL like
`https://your-app-name.streamlit.app` — perfect for an internship report demo link.

### Step 1 — Push the project to GitHub
1. Create a free GitHub account if you don't have one: https://github.com/join
2. Create a new **public** repository, e.g. `employee-promotability-prediction`
   (don't initialize with a README, since you already have one).
3. In your project folder, run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Employee Promotability Prediction"
   git branch -M main
   git remote add origin https://github.com/<your-username>/employee-promotability-prediction.git
   git push -u origin main
   ```

### Step 2 — Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **"Create app"** → **"Deploy a public app from GitHub"**.
3. Select:
   - **Repository:** `<your-username>/employee-promotability-prediction`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **"Deploy"**. The first build takes 2–5 minutes while it installs
   `requirements.txt`.
5. You'll get a public URL such as
   `https://employee-promotability-prediction-<random>.streamlit.app` —
   put this link in your internship report.

**Important:** make sure `data/employee_data.csv` and the `model/` folder
(with `promotability_model.pkl`, `column_meta.json`, `metrics.json`) are
committed to the repo — the app loads them directly, no retraining needed
on the server.

### Updating the app later
Any time you `git push` new changes to the `main` branch, Streamlit Community
Cloud automatically redeploys the app within a minute or two.

---

## 🌐 Alternative free hosting options

| Platform | Notes |
|---|---|
| **Hugging Face Spaces** (Streamlit SDK) | Free, generous limits, good if you already have a HF account. Create a Space → SDK: Streamlit → push the same files. |
| **Render.com (free web service)** | Works for Flask/FastAPI too if you later extend the project; free tier sleeps after inactivity. |
| **Railway.app** | Free trial credits; simple GitHub-connected deploys. |

Streamlit Community Cloud is recommended here since it's purpose-built for
Streamlit apps, requires zero server config, and is completely free for
public repos.

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 86.6% |
| Precision | 72.6% |
| Recall | 63.1% |
| F1-score | 67.5% |
| ROC-AUC | 0.907 |

See `model/feature_importance.png` and `model/confusion_matrix.png` for
visuals, and `notebooks/EDA_and_Model_Training.ipynb` for the full analysis
walkthrough (useful for your report's methodology/results sections).

**Top predictors of promotability:** KPI achievement %, manager rating,
last performance score, training score, number of trainings attended.

---

## ⚠️ Disclaimer

This project uses a **fully synthetic** dataset generated for educational
purposes only. It is not based on real employee data and should not be used
for actual HR or promotion decisions.

---

## 📝 Suggested report sections (mapping to this project)

- **Introduction / Problem Statement** → predicting employee promotability
  to support data-driven HR decisions.
- **Dataset** → `generate_data.py`, describe the 16 features + target.
- **EDA** → `notebooks/EDA_and_Model_Training.ipynb` sections 3–5.
- **Methodology** → preprocessing pipeline + Random Forest in `train_model.py`.
- **Results** → metrics table above, confusion matrix, feature importance.
- **Deployment** → Streamlit app + public URL from Streamlit Community Cloud.
- **Conclusion & Future Work** → try XGBoost/LightGBM, add SHAP explainability,
  connect to a real HRMS dataset, add authentication for HR-only access.
