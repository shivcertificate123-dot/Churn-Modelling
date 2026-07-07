import streamlit as st
import pickle
import numpy as np
import tensorflow as tf

@st.cache_resource
def load_assets():
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    model = tf.keras.models.load_model('churn_model.keras')
    return scaler, model

scaler, model = load_assets()

st.set_page_config(page_title='Bank Churn Predictor', layout='centered')
st.title('Bank Customer Churn Predictor')

col1, col2 = st.columns(2)
with col1:
    geography = st.selectbox('Geography', ['France', 'Germany', 'Spain'])
    credit_score = st.number_input('Credit Score', 300, 850, 600)
    gender = st.selectbox('Gender', ['Female', 'Male'])
    age = st.number_input('Age', 18, 92, 35)
    tenure = st.number_input('Tenure', 0, 10, 5)

with col2:
    balance = st.number_input('Balance', 0.0, 250000.0, 0.0)
    num_products = st.number_input('Number of Products', 1, 4, 1)
    has_crcard = st.selectbox('Has Credit Card?', [1, 0])
    is_active = st.selectbox('Is Active Member?', [1, 0])
    salary = st.number_input('Estimated Salary', 0.0, 200000.0, 50000.0)

if st.button('Predict'):
    # Exact order identified from Scaler Training Statistics:
    # France(0.51), Germany(0.24), Spain(0.24), CreditScore(646), Gender(0.54), Age(39), ...
    geo_f = 1.0 if geography == 'France' else 0.0
    geo_g = 1.0 if geography == 'Germany' else 0.0
    geo_s = 1.0 if geography == 'Spain' else 0.0
    gender_v = 1.0 if gender == 'Male' else 0.0

    input_data = [
        geo_f, geo_g, geo_s,
        float(credit_score),
        gender_v,
        float(age),
        float(tenure),
        float(balance),
        float(num_products),
        float(has_crcard),
        float(is_active),
        float(salary)
    ]

    input_array = np.array([input_data], dtype=np.float32)
    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input, verbose=0)
    prob = float(prediction[0][0])

    st.divider()
    st.metric(label='Churn Probability', value=f'{prob*100:.2f}%')
    
    if prob > 0.5:
        st.error('Result: Highly Likely to Churn')
    else:
        st.success('Result: Likely to Stay')
