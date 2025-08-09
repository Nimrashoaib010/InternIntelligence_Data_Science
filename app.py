import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder

# ---- PAGE CONFIG ----
st.set_page_config(page_title="Universal Data Analyzer", layout="wide")

# ---- SIDEBAR NAVIGATION ----
menu = st.sidebar.radio("📂 Navigation", ["🏠 Home", "📤 Upload Data", "🔍 Data Preview", "🤖 Prediction", "ℹ️ About"])

# ---- SESSION STATE FOR DF ----
if 'df' not in st.session_state:
    st.session_state.df = None

# ---- HOME ----
if menu == "🏠 Home":
    st.markdown("""
        <div style='background-color:#003366; padding:20px; border-radius:10px'>
            <h2 style='color:white; text-align:center;'>📊 Universal Data Analyzer with ML</h2>
        </div>
    """, unsafe_allow_html=True)
    st.write("Welcome! This app helps you upload any dataset, clean it, analyze it, and run ML models (classification).")

# ---- UPLOAD ----
elif menu == "📤 Upload Data":
    st.header("📤 Upload Your CSV File")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success("✅ File uploaded successfully!")
        st.dataframe(df.head())

# ---- DATA PREVIEW ----
elif menu == "🔍 Data Preview":
    st.header("🔍 Dataset Preview & Summary")
    df = st.session_state.df
    if df is not None:
        st.subheader("📝 First Five Rows")
        st.dataframe(df.head())

        st.subheader("📊 Data Summary")
        st.write(f"🔢 Shape: {df.shape}")
        st.write("📌 Column Types:")
        st.write(df.dtypes)

        st.subheader("🧹 Missing Values")
        st.write(df.isnull().sum())

        st.subheader("📈 Statistical Overview")
        st.dataframe(df.describe())

        st.subheader("📊 Bar Chart of a Categorical Column")
        cat_cols = df.select_dtypes(include='object').columns.tolist()
        if cat_cols:
            bar_col = st.selectbox("Select column for bar chart", cat_cols)
            fig, ax = plt.subplots()
            df[bar_col].value_counts().plot(kind='bar', color='teal', ax=ax)
            st.pyplot(fig)
        else:
            st.info("No categorical columns available for bar chart.")
    else:
        st.warning("⚠️ Please upload data first.")
    

# ---- PREDICTION ----
elif menu == "🤖 Prediction":
    st.header("🤖 ML Prediction & Evaluation")
    df = st.session_state.df
    if df is not None:
        st.subheader("🎯 Select Target Column")
        target = st.selectbox("Select the target (label) column", df.columns)
        if target:
            X = df.drop(columns=[target])
            y = df[target]

            # Encode non-numeric columns
            for col in X.columns:
                if X[col].dtype == "object":
                    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
            if y.dtype == "object":
                y = LabelEncoder().fit_transform(y)

            if len(df) < 2:
                st.error("Dataset must contain at least 2 rows for training.")
            else:
                # Train/Test Split
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                # Model
                model = RandomForestClassifier()
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                st.subheader("📊 Classification Report")
                st.text(classification_report(y_test, preds))

                f1 = f1_score(y_test, preds, average='weighted')
                st.success(f"🔥 Weighted F1 Score: `{round(f1, 2)}`")

                st.subheader("📌 Feature Importance")
                feat_imp = pd.Series(model.feature_importances_, index=X.columns)
                fig, ax = plt.subplots()
                feat_imp.nlargest(10).plot(kind='barh', ax=ax, color='coral')
                plt.xlabel("Importance")
                st.pyplot(fig)
    else:
        st.warning("⚠️ Please upload data first.")

# ---- ABOUT ----
elif menu == "ℹ️ About":
    st.header("ℹ️ About This App")
    st.markdown("""
    - ✅ Upload any CSV data file
    - 🔍 View data summary and insights
    - 🤖 Build ML model automatically using Random Forest
    - 📈 Get classification report and F1 Score
    - 👩‍💻 Developer: **Nimra Shoaib**
    """)

