# %%writefile app.py
import streamlit as st
import numpy as np
import tensorflow as tf
import sklearn
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Load the trained model
model = tf.keras.models.load_model('breast_cancer_model.h5')

# Load the breast cancer dataset to fit the scaler
breast_cancer_ds = sklearn.datasets.load_breast_cancer()
df = pd.DataFrame(breast_cancer_ds.data, columns=breast_cancer_ds.feature_names)

# Fit the scaler
scaler = StandardScaler()
scaler.fit(df)


def predict_cancer(input_data):
    # Convert the input data to a numpy array
    input_data_as_numpy_array = np.asarray(input_data)

    # Reshape the numpy array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    # Standardize the input data
    input_data_scaled = scaler.transform(input_data_reshaped)

    # Make the prediction
    prediction = model.predict(input_data_scaled)

    # Get the predicted label
    predicted_label = np.argmax(prediction)

    if predicted_label == 0:
        return 'The tumor is Malignant'
    else:
        return 'The tumor is Benign'

st.title('Breast Cancer Prediction App')

st.write('Enter the values for the following features to predict if the tumor is Malignant or Benign:')

# Create input fields for each feature
input_features = []
for feature_name in breast_cancer_ds.feature_names:
    value = st.number_input(feature_name, value=0.0)
    input_features.append(value)

if st.button('Predict'):
    prediction_result = predict_cancer(input_features)
    st.success(prediction_result)
    st.success('A benign tumor is non-cancerous, grows slowly, and stays in one place without spreading to other parts of the body. A malignant tumor is cancerous, can grow and spread aggressively into nearby tissues and distant organs through the bloodstream or lymphatic system, a process called metastasis')