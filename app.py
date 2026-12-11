import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Prediction")
st.write("Predict the estimated survival chance of a Titanic passenger.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Sex", ["Female", "Male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        chance = model.predict_proba(row)[0][1]

        st.metric("Estimated Survival Chance", f"{chance:.0%}")

        if chance >= 0.5:
            st.success("The model predicts a higher chance of survival.")
        else:
            st.warning("The model predicts a lower chance of survival.")

    except FileNotFoundError:
        st.error("Model file is missing.")

st.caption("Educational project based on the historical Titanic dataset.")
