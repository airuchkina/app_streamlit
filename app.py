import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from pickle import dump, load
from model import fix_torque, nan_create
import re


st.set_page_config(page_title="Linear Regression Dashboard", layout="wide")

@st.cache_resource
def load_model(path="model_1.pkl"):
    with open(path, "rb") as file:
        model = load(file)
    return model

model = load_model('model_1.pkl')

# EDA 
st.header("EDA")
data_file = st.file_uploader("Загрузите CSV файл для EDA", type="csv")

if data_file:
    df = pd.read_csv(data_file)
    df = fix_torque(df)
    df = nan_create(df)
    
    tab1, tab2, tab3 = st.tabs(["Корреляции", "Матрица признаков (Pairplot)", "Распределение цен"])
    
    with tab1:
        st.subheader("Корреляции")
        target_cols = ['year', 'selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        corr_matrix = df[target_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='RdBu', ax=ax)
        st.pyplot(fig)


    with tab2:
        st.subheader("Взаимосвязи признаков")
        # Ограничиваем выборку, чтобы не зависло
        sample_df = df.sample(min(20000, len(df)))
        fig = sns.pairplot(sample_df, diag_kind='kde')
        st.pyplot(fig)

    with tab3:
        st.subheader("Гистограмма цены")
        fig, ax = plt.subplots()
        sns.histplot(df['selling_price'], kde=True, color='skyblue')
        st.pyplot(fig)


#  Визуализация весов 
feature_names = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque',
       'max_torque_rpm', 'fuel_Diesel', 'fuel_LPG', 'fuel_Petrol',
       'seller_type_Individual', 'seller_type_Trustmark Dealer',
       'transmission_Manual', 'owner_Fourth & Above Owner',
       'owner_Second Owner', 'owner_Test Drive Car', 'owner_Third Owner',
       'seats_4', 'seats_5', 'seats_6', 'seats_7', 'seats_8', 'seats_9',
       'seats_10', 'seats_14', 'name_BMW', 'name_Chevrolet', 'name_Datsun',
       'name_Fiat', 'name_Ford', 'name_Honda', 'name_Hyundai', 'name_Jaguar',
       'name_Jeep', 'name_Mahindra', 'name_Maruti', 'name_Mercedes-Benz',
       'name_Mitsubishi', 'name_Nissan', 'name_Renault', 'name_Skoda',
       'name_Tata', 'name_Toyota', 'name_Volkswagen', 'name_Volvo',
       'name_other']
       
st.header("2. Интерпретация модели")

final_model = model.named_steps['ridge']

weights_df = pd.DataFrame({
            'Признак': feature_names,
            'Вес': final_model.coef_
    }).sort_values(by='Вес', ascending=False)
    
fig, ax = plt.subplots(figsize=(10, 8))

sns.barplot(data=weights_df, x='Вес', y='Признак', ax=ax)

plt.title("Влияние факторов", fontsize=14)
plt.xlabel("Вес")
plt.ylabel("Признаки")
plt.grid(axis='x', linestyle='--', alpha=0.6)

st.pyplot(fig)


# Предсказание
st.header("3. Получение предсказания")

test_file = st.file_uploader("Загрузите CSV для предсказаний", type="csv", key="pred_upload")
if test_file:
    test_df = pd.read_csv(test_file)
    preds = model.predict(test_df)
    test_df['Prediction'] = preds
    st.write(test_df)
    st.download_button("Скачать результаты", test_df.to_csv(index=False), "preds.csv")
