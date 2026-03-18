# -*- coding: utf-8 -*-
"""
Created on Sat Mar  7 22:39:17 2026

@author: ak
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report

df = pd.read_csv("loanapr/loan_data.csv")

print(f"head of csv:\n{df.head()}\n")

print(f"NA vals of all of csv:\n{df.isna().sum()}\n")

print(f"types of columns:\n{df.dtypes}\n")


print(f"shape of data:\n{df.shape}\n")

# no na data

print(
    f"most popular edu:\n{df['person_education'].mode()[0]}\n"
)  # bachelor most for edu

#
print(
    f"approved credit or not stat:\n{df['loan_status'].value_counts(normalize=True)}\n"
)

df = df[df["person_age"] < 100]
df = df[df["person_income"] < 1_000_000]
df = df.reset_index(drop=True)  # add this
print(df.describe())
cat_cols = df.select_dtypes(include=["str"]).columns.tolist()
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
ohe = encoder.fit_transform(df[cat_cols])
ohe_df = pd.DataFrame(ohe, columns=encoder.get_feature_names_out(cat_cols))

df_encoded = pd.concat([df.drop(columns=cat_cols), ohe_df], axis=1)

print(df_encoded.head())

X = df_encoded.drop(columns=["loan_status"])

y = df_encoded["loan_status"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_res, y_train_res)

pred = model.predict(X_val)

acc = accuracy_score(y_val, pred)

print(f"accuracy: {acc}")

print(df["loan_status"].value_counts(normalize=True))


print(classification_report(y_val, pred))


importances = pd.Series(model.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False).head(10))
