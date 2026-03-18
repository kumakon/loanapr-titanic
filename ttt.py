# -*- coding: utf-8 -*-
"""
Created on Sat Mar  7 00:11:25 2026

@author: ak
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

a = np.array([[1, 2], [4, 5]])


b = np.array([3, 4])
x = np.linalg.solve(a, b)


df = pd.read_csv("tit/train.csv")

df.head(), df.tail()

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Age"].isna().sum()

df["Cabin"] = df["Cabin"].fillna("Unknown")

df["Cabin"] = df["Cabin"].str[0]

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = df.drop(["Name", "Ticket"], axis=1)

le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])
df["Embarked"] = le.fit_transform(df["Embarked"])
df["Cabin"] = le.fit_transform(df["Cabin"])


X = df.drop("Survived", axis=1)
y = df["Survived"]
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10)
model.fit(X_train, y_train)

pred = model.predict(X_val)

print(accuracy_score(y_val, pred))
