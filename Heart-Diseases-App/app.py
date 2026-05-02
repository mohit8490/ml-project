# app.py

import joblib
import pandas as pd
import streamlit as st

# *********************************************************************
# Load saved model, scaler, and columns
# *********************************************************************

model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

# *********************************************************************
# UI
# *********************************************************************

st.title('💗 Heart Stroke Risk Prediction')
st.markdown('Provide the following details to check your heart stroke risk:')

# --- Numeric Inputs ---
age        = st.slider('Age', 18, 100, 24)
resting_bp = st.slider('Resting Blood Pressure (mm Hg)', 0, 200, 120)   # allow 0 for safety
cholesterol= st.slider('Cholesterol (mg/dL)', 0, 600, 200)
max_hr     = st.slider('Max Heart Rate', 60, 220, 150)
oldpeak    = st.slider('Oldpeak (ST Depression)', 0.0, 6.0, 0.0, step=0.01)
fasting_bs = st.selectbox('Fasting Blood Sugar > 120 mg/dL', [0, 1])

# --- Categorical Inputs ---
sex             = st.selectbox('Sex', ['M', 'F'])
chest_pain_type = st.selectbox('Chest Pain Type', ['ATA', 'NAP', 'ASY', 'TA'])
resting_ecg     = st.selectbox('Resting ECG', ['Normal', 'ST', 'LVH'])
exercise_angina = st.selectbox('Exercise Induced Angina', ['N', 'Y'])
st_slope        = st.selectbox('ST Slope', ['Up', 'Flat', 'Down'])


# *********************************************************************
# Prediction
# *********************************************************************

if st.button('Predict'):

    # ✅ handle 0 values same as training
    if cholesterol == 0:
        cholesterol = 200
    if resting_bp == 0:
        resting_bp = 120

    # Step 1: Raw input
    raw_input = pd.DataFrame([{
        'Age'           : age,
        'Sex'           : sex,
        'ChestPainType' : chest_pain_type,
        'RestingBP'     : resting_bp,
        'Cholesterol'   : cholesterol,
        'FastingBS'     : fasting_bs,
        'RestingECG'    : resting_ecg,
        'MaxHR'         : max_hr,
        'ExerciseAngina': exercise_angina,
        'Oldpeak'       : oldpeak,
        'ST_Slope'      : st_slope
    }])

    # Step 2: Encoding
    raw_encoded = pd.get_dummies(raw_input, drop_first=True, dtype=float)

    # Step 3: Align columns
    raw_encoded = raw_encoded.reindex(columns=columns, fill_value=0)

    # Step 4: Scaling
    numeric_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    raw_encoded[numeric_features] = scaler.transform(raw_encoded[numeric_features])

    # Step 5: Prediction
    prediction = model.predict(raw_encoded)[0]

    # Step 6: Output
    if prediction == 1:
        st.error('🚨 High Risk of Heart Disease')
    else:
        st.success('✅ Low Risk of Heart Disease')