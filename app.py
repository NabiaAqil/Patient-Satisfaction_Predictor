import streamlit as st
import pandas as pd
import numpy as np
import pickle

@st.cache_data 
def load_resources():
    try:
        with open('logistic_model.pkl', 'rb') as model_file:
            artifacts = pickle.load(model_file)
  
        df_raw = pd.read_csv("pakistan_healthcare_dataset.csv")
        return artifacts, df_raw
    except FileNotFoundError:
        return None, None

artifacts, df_raw = load_resources()

if artifacts is None or df_raw is None:
    st.error("❌ 'logistic_model.pkl' ya 'pakistan_healthcare_dataset.csv' file nahi mili! Check karein.")
    st.stop()

model = artifacts['model']
scaler = artifacts['scaler']
model_columns = artifacts['model_columns']

# 2. 🎨 Website Design
st.set_page_config(page_title="Healthcare Insights", layout="centered")
st.title("🏥 Pakistan Healthcare Insights")
st.subheader("Interactive Patient Satisfaction Model (Accuracy: 83%)")
st.write("Apne mutaliqa Province aur Hospital ke options select karke prediction check karein.")

st.markdown("---")


all_provinces = sorted(df_raw['Province'].unique().tolist())
province = st.selectbox("🗺️ 1. Sabse Pehle Province Select Karein", all_provinces)

df_filtered_prov = df_raw[df_raw['Province'] == province]

available_sectors = sorted(df_filtered_prov['Sector'].unique().tolist())
sector = st.selectbox("🏢 2. Sector Select Karein", available_sectors)

df_filtered_sect = df_filtered_prov[df_filtered_prov['Sector'] == sector]

available_types = sorted(df_filtered_sect['Hospital_Type'].unique().tolist())
hospital_type = st.selectbox("🏥 3. Hospital Type Select Karein", available_types)

st.markdown("---")

# 📥 Baqi Inputs (Numbers aur Emergency)
col1, col2 = st.columns(2)

with col1:
    emergency_dept = st.selectbox("🚨 Emergency Department?", ['Yes', 'No'])
    total_beds = st.number_input("🛏️ Total Beds", min_value=10, max_value=5000, value=100)

with col2:
    total_doctors = st.number_input("👨‍⚕️ Total Doctors", min_value=2, max_value=500, value=20)
    avg_cost = st.number_input("💰 Average Treatment Cost (PKR)", min_value=100, max_value=500000, value=5000)

waiting_time = st.number_input("⏳ Waiting Time (Minutes)", min_value=5, max_value=300, value=60)

total_patients_est = total_beds * 2 if total_beds > 0 else 1
doc_patient_ratio = total_doctors / total_patients_est

st.markdown("---")

if st.button("🚀 Predict Satisfaction"):
   
    input_data = pd.DataFrame([{
        'Total_Beds': total_beds,
        'Total_Doctors': total_doctors,
        'Doctor_Patient_Ratio': doc_patient_ratio,
        'Average_Treatment_Cost': avg_cost,
        'Waiting_Time_Minutes': waiting_time,
        'Province': province,
        'Sector': sector,
        'Hospital_Type': hospital_type,
        'Emergency_Department': emergency_dept
    }])
    
    input_encoded = pd.get_dummies(input_data, dtype=int)
    
    for col in model_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
            
    input_encoded = input_encoded[model_columns]
    
    input_scaled = scaler.transform(input_encoded)
    
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0][1]
    
    if prediction == 1:
        st.success(f"🥳 **Patient Satisfied Hoga!** (Satisfaction Probability: {prediction_proba*100:.2f}%)")
    else:
        st.error(f"😞 **Patient Unsatisfied Hoga!** (Satisfaction Probability: {prediction_proba*100:.2f}%)")
