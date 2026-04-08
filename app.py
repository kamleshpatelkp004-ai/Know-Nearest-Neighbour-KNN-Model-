import streamlit as st

import pandas as pd

from sklearn.neighbors import KNeighborsClassifier

st.title("Student Result Prediction (KNN)")

# Load data

df = pd.read_csv("student.csv")

st.subheader("Student Dataset")

st.dataframe(df)

# Model

model = KNeighborsClassifier(n_neighbors=3)

model.fit(df[["Hours", "Attendance"]], df["Result"])

# Inputs

hours = st.number_input("Study Hours:", 0, 12)

attendance = st.number_input("Attendance (%):", 0, 100)

# Prediction

pred = model.predict([[hours, attendance]])

if pred[0] == 1:

    st.success("Student will PASS ✅")

else:

    st.error("Student will FAIL ❌")