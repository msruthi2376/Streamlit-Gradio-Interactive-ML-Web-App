
import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# Maintain the same feature order used during training
feature_order = ['Pclass', 'Sex', 'Age', 'Fare']

# Load model only once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# Check whether model file exists
if not os.path.exists("model.joblib"):
    st.error("Model file is missing! Please add model.joblib to the project folder.")
    st.stop()

try:
    model = load_model()
except Exception:
    st.error("Unable to load the model. Please check your model file.")
    st.stop()

# Application title
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details to predict the probability of survival."
)

st.subheader("Passenger Information")

# Passenger Class
pclass = st.selectbox(
    "Passenger Class",
    options=[1, 2, 3],
    index=2
)

# Sex
sex_option = st.radio(
    "Select Sex",
    options=["Male", "Female"]
)

# Convert sex into numerical value
sex = 0 if sex_option == "Male" else 1

# Age
age = st.slider(
    "Passenger Age",
    min_value=0,
    max_value=80,
    value=30
)

# Fare
fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=520.0,
    value=32.2,
    step=0.1
)

st.subheader("Survival Prediction")

if st.button("Predict Survival", type="primary"):

    try:
        # Create one-row DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=feature_order
        )

        # Predict survival probability
        probabilities = model.predict_proba(input_data)

        # Find probability corresponding to survived = 1
        survived_index = list(model.classes_).index(1)

        survival_probability = probabilities[0][survived_index] * 100

        # Display result
        st.metric(
            label="Survival Probability",
            value=f"{survival_probability:.2f}%"
        )

        if survival_probability >= 50:
            st.success("The model predicts a higher probability of survival.")
        else:
            st.warning("The model predicts a lower probability of survival.")

    except (ValueError, TypeError, IndexError):
        st.error("Invalid passenger details. Please check your inputs.")

    except Exception:
        st.error("Unable to generate prediction. Please try again.")

st.divider()

st.caption(
    "This application uses a Decision Tree Classifier trained "
    "on the Titanic passenger dataset. It learns from passenger "
    "class, sex, age and fare to estimate survival probability. "
    "This is an educational machine learning example and not "
    "a real-world prediction or advice."
)

st.info(
    "Note: The displayed probability is an estimate generated "
    "by the trained machine learning model."
)
