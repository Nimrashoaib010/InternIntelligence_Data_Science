import streamlit as st
import pandas as pd

def clean_data(df):
    # Basic Cleaning: Remove nulls, duplicates
    df = df.drop_duplicates()
    df = df.dropna()
    return df

def analyze_data(df):
    st.write("📊 Columns:", df.columns.tolist())
    st.write("📏 Shape:", df.shape)
    st.write("🧮 Summary Stats:")
    st.dataframe(df.describe())

def predict_data(df):
    st.warning("Prediction logic not implemented yet.")
    st.info("This section is a placeholder for ML prediction and F1 Score evaluation.")
