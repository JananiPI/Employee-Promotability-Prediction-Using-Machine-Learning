"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC HR dataset used to train the
Employee Promotability Prediction model.

The target label `promotable` is generated using a weighted rule-based
formula (plus random noise) so that it correlates sensibly with
performance-related features - this mimics how promotion decisions
actually work in a company, while keeping the dataset fully synthetic
and safe to publish/host.

Run:
    python generate_data.py
Output:
    data/employee_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 4000  # number of synthetic employee records

departments = ["Sales", "Engineering", "HR", "Finance", "Marketing", "Operations", "IT Support"]
education_levels = ["Bachelors", "Masters", "PhD", "Diploma"]
regions = ["North", "South", "East", "West", "Central"]

df = pd.DataFrame({
    "employee_id": range(1001, 1001 + N),
    "age": np.random.randint(21, 58, N),
    "department": np.random.choice(departments, N, p=[0.22, 0.25, 0.08, 0.12, 0.13, 0.12, 0.08]),
    "region": np.random.choice(regions, N),
    "education": np.random.choice(education_levels, N, p=[0.5, 0.32, 0.08, 0.10]),
    "years_at_company": np.round(np.random.exponential(scale=4, size=N).clip(0.2, 30), 1),
    "previous_promotions": np.random.poisson(0.7, N).clip(0, 6),
    "no_of_trainings": np.random.poisson(2.2, N).clip(0, 10),
    "avg_training_score": np.random.normal(68, 14, N).clip(30, 100).round(1),
    "kpi_met_percent": np.random.normal(70, 18, N).clip(0, 100).round(1),
    "projects_handled": np.random.poisson(5, N).clip(0, 25),
    "avg_working_hours": np.random.normal(8.4, 1.1, N).clip(5, 13).round(1),
    "manager_rating": np.random.choice([1, 2, 3, 4, 5], N, p=[0.04, 0.10, 0.28, 0.36, 0.22]),
    "attendance_percent": np.random.normal(93, 6, N).clip(60, 100).round(1),
    "awards_won": np.random.choice([0, 1], N, p=[0.85, 0.15]),
    "certifications": np.random.poisson(1.1, N).clip(0, 8),
    "last_performance_score": np.random.normal(3.4, 0.9, N).clip(1, 5).round(1),
})

# ---- Age-consistent tenure guard --------------------------------------
max_possible_tenure = (df["age"] - 20).clip(lower=0.5)
df["years_at_company"] = np.minimum(df["years_at_company"], max_possible_tenure)

# ---- Build a promotability "score" from weighted signals --------------
score = (
    0.18 * (df["kpi_met_percent"] / 100)
    + 0.16 * (df["manager_rating"] / 5)
    + 0.14 * (df["last_performance_score"] / 5)
    + 0.12 * (df["avg_training_score"] / 100)
    + 0.10 * (df["no_of_trainings"] / 10)
    + 0.08 * (df["projects_handled"] / 25)
    + 0.08 * (df["certifications"] / 8)
    + 0.06 * df["awards_won"]
    + 0.05 * (df["attendance_percent"] / 100)
    + 0.03 * (np.minimum(df["years_at_company"], 10) / 10)
    - 0.05 * (df["previous_promotions"] / 6)  # recently promoted -> less likely again soon
)

# normalize score to 0-1 and add noise for realism
score = (score - score.min()) / (score.max() - score.min())
noise = np.random.normal(0, 0.07, N)
final_score = (score + noise).clip(0, 1)

# top ~22% become "promotable" (roughly mimics real promotion rates)
threshold = np.quantile(final_score, 0.78)
df["promotable"] = (final_score >= threshold).astype(int)

# shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("data/employee_data.csv", index=False)
print(f"Saved {len(df)} rows to data/employee_data.csv")
print(df["promotable"].value_counts(normalize=True).rename("proportion"))
