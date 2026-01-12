import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Your Model and Scaler ---
try:
    scaler = joblib.load('final_scaler.joblib')
    model = joblib.load('final_model.joblib')
except FileNotFoundError:
    st.error("Model or scaler files not found. Make sure 'final_scaler.joblib' and 'final_model.joblib' are in this folder.")
    st.stop()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# --- 2. Your Top 15 Feature Names ---
# This is the CORRECT list you just provided
top_feature_names = [
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Tuition fees up to date',
    'Age at enrollment',
    'Curricular units 2nd sem (evaluations)',
    'Admission grade',
    'Course',
    'Previous qualification (grade)',
    'Application mode',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (enrolled)',
    "Mother's occupation",
    'Curricular units 2nd sem (enrolled)'
]

# --- 3. Set Up the App Interface ---
st.title('Student Dropout Prediction System 🎓')
st.sidebar.header('Enter Student Information')

# --- 4. Create Input Widgets for Each Feature ---
# This dictionary will hold all the user's inputs
input_data = {}

st.sidebar.write(f"Please fill in all {len(top_feature_names)} fields:")
for feature in top_feature_names:
    # --- Smart Input Creation ---
    # We customize the input widget based on the feature name
    
    if 'grade' in feature.lower():
        # For grade-related features, use a float input
        input_data[feature] = st.sidebar.number_input(f'{feature}', min_value=0.0, max_value=20.0, value=10.0, step=0.1)
    
    elif feature == 'Tuition fees up to date':
        # This is a binary (0 or 1) feature
        input_data[feature] = st.sidebar.selectbox(f'{feature}', [0, 1], help="0 = Overdue, 1 = Up to date")
    
    elif feature == 'Course' or feature == 'Application mode' or feature == "Mother's occupation":
        # These are categorical IDs from your dataset
        input_data[feature] = st.sidebar.number_input(f'{feature}', value=1, step=1, help="Enter the numeric ID for this category.")
        
    else:
        # Default to a whole number input for everything else
        input_data[feature] = st.sidebar.number_input(f'{feature}', value=0, step=1)

# --- 5. Create the Prediction Button ---
if st.sidebar.button('Predict Dropout Risk'):

    # --- 6. Prepare Data and Predict ---
    try:
        # Convert the input dictionary to a DataFrame
        # It must have the same column order as your training data
        input_df = pd.DataFrame([input_data], columns=top_feature_names)
        
        st.subheader('Input Data:')
        st.write(input_df)

        # 1. Scale the input data
        input_scaled = scaler.transform(input_df)
        
        # 2. Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]

        st.subheader('Prediction Result')
        
        # Binary model: 1 = Dropout, 0 = Not Dropout
        if prediction == 1:
            dropout_confidence = prediction_proba[1] * 100
            st.error(f'Prediction: AT-RISK of Dropout (Confidence: {dropout_confidence:.2f}%)')
            st.warning('Action: Recommend for personalized counseling.')
        else:
            retention_confidence = prediction_proba[0] * 100
            st.success(f'Prediction: NOT at-risk (Confidence: {retention_confidence:.2f}%)')

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")