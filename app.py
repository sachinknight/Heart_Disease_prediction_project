import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

MODEL_PATH = "model.pkl"
DATA_PATH = "heart.csv"
FEATURE_COLUMNS = [
    "sex", "age", "cp", "thalach", "ca",
    "thal", "oldpeak", "exang", "slope"
]


def build_and_save_model():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["target"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        feature_count = getattr(model, "n_features_in_", None)
        if feature_count != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Saved model expects {feature_count} features, but app provides {len(FEATURE_COLUMNS)}."
            )
        return model
    except Exception as exc:
        st.warning(
            "Saved model is incompatible or missing. Training a fresh model from heart.csv."
        )
        return build_and_save_model()


# Load trained model
model = load_model()

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction System")
st.write("Enter patient details and click Predict.")

# ---------------------------
# Input Section
# ---------------------------

col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Gender", ["Female", "Male"])
    sex = 0 if sex == "Female" else 1

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=40
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3]
    )

    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=50,
        max_value=250,
        value=150
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3, 4]
    )

with col2:
    thal = st.selectbox(
        "Thalassemia",
        [0, 1, 2, 3]
    )

    oldpeak = st.number_input(
        "Oldpeak",
        min_value=0.0,
        max_value=10.0,
        value=1.0
    )

    exang = st.selectbox(
        "Exercise-Induced Angina",
        ["No", "Yes"]
    )
    exang = 0 if exang == "No" else 1

    slope = st.selectbox(
        "Slope",
        [0, 1, 2]
    )

# ---------------------------
# Prediction
# ---------------------------

if st.button("Predict Heart Disease"):

    features = np.array([
        sex,
        age,
        cp,
        thalach,
        ca,
        thal,
        oldpeak,
        exang,
        slope
    ]).reshape(1, -1)

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Heart Disease Detected")
        st.write(
            f"Probability: **{probability[1]*100:.2f}%**"
        )
    else:
        st.success("✅ No Heart Disease")
        st.write(
            f"Probability: **{probability[0]*100:.2f}%**"
        )

# ---------------------------
# Feature Information
# ---------------------------

st.markdown("---")
st.subheader("Feature Information")

st.table({
    "Feature": [
        "sex", "age", "cp", "thalach",
        "ca", "thal", "oldpeak",
        "exang", "slope"
    ],
    "Description": [
        "Gender",
        "Age",
        "Chest Pain Type",
        "Maximum Heart Rate",
        "Major Vessels",
        "Thalassemia",
        "ST Depression",
        "Exercise Induced Angina",
        "ST Segment Slope"
    ]
})