import streamlit as st
import pandas as pd
import requests
import json
import plotly.express as px
import plotly.graph_objects as go
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Set page configuration
st.set_page_config(
    page_title="Social Media Addiction Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .prediction-header {
        font-size: 1.8rem;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .not-addicted {
        background-color: #C8E6C9;
        border: 2px solid #4CAF50;
        color: #2E7D32;
    }
    .slightly-addicted {
        background-color: #FFECB3;
        border: 2px solid #FFC107;
        color: #F57C00;
    }
    .addicted {
        background-color: #FFCDD2;
        border: 2px solid #F44336;
        color: #C62828;
    }
    .info-text {
        font-size: 1rem;
        color: #616161;
        text-align: center;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1E88E5;
        margin-bottom: 1rem;
    }
    .stButton > button {
        background-color: #1E88E5;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-size: 1rem;
        font-weight: bold;
        cursor: pointer;
        transition: background-color 0.3s;
    }
    .stButton > button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1 class='main-header'>📱 Social Media Addiction Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='info-text'>Aplikasi ini menggunakan Machine Learning dengan Pipeline untuk memprediksi tingkat adiksi media sosial berdasarkan berbagai faktor perilaku dan demografis.</p>", unsafe_allow_html=True)

# Configuration for API or local model
USE_API = st.sidebar.checkbox("Gunakan API Backend", value=False, help="Centang untuk menggunakan API backend, kosongkan untuk menggunakan model lokal")

if USE_API:
    BACKEND_URL = st.sidebar.text_input("Backend URL", value="http://localhost:8000", help="URL backend API")
else:
    st.sidebar.info("Menggunakan model lokal (embedded)")

# Sample data for local model training (if not using API)
@st.cache_data
def get_sample_data():
    """Generate sample data for model training"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'Age': np.random.randint(18, 25, n_samples),
        'Gender': np.random.choice(['Male', 'Female', 'Non-binary'], n_samples),
        'Academic_Level': np.random.choice(['Undergraduate', 'Graduate', 'Postgraduate', 'High School'], n_samples),
        'Country': np.random.choice(['Indonesia', 'India', 'United States', 'United Kingdom', 'Japan'], n_samples),
        'Avg_Daily_Usage_Hours': np.random.uniform(1, 12, n_samples),
        'Most_Used_Platform': np.random.choice(['Instagram', 'TikTok', 'Facebook', 'Twitter', 'YouTube'], n_samples),
        'Affects_Academic_Performance': np.random.choice(['Yes', 'No'], n_samples),
        'Sleep_Hours_Per_Night': np.random.uniform(4, 10, n_samples),
        'Mental_Health_Score': np.random.randint(1, 11, n_samples),
        'Relationship_Status': np.random.choice(['Single', 'In a relationship', 'Married'], n_samples),
        'Conflicts_Over_Social_Media': np.random.uniform(0, 5, n_samples),
    }
    
    # Create target variable based on some logic
    addiction_scores = []
    for i in range(n_samples):
        score = 5  # base score
        if data['Avg_Daily_Usage_Hours'][i] > 8:
            score += 2
        if data['Mental_Health_Score'][i] < 5:
            score += 1
        if data['Conflicts_Over_Social_Media'][i] > 3:
            score += 1
        if data['Sleep_Hours_Per_Night'][i] < 6:
            score += 1
        
        score = min(9, max(2, score))  # clamp between 2-9
        addiction_scores.append(score)
    
    data['Addicted_Score'] = addiction_scores
    
    return pd.DataFrame(data)

@st.cache_resource
def train_local_model():
    """Train model locally and return pipeline and label encoder"""
    
    # Get sample data
    df = get_sample_data()
    
    # Define the mapping function for Addicted_Score
    def categorize_addiction(score):
        if 1 <= score <= 3:
            return "not addicted"
        elif 4 <= score <= 6:
            return "slightly addicted"
        elif 7 <= score <= 9:
            return "addicted"
        else:
            return "unknown"
    
    # Apply the mapping
    df["Addiction_Category"] = df["Addicted_Score"].apply(categorize_addiction)
    
    # Separate features and target
    X = df.drop(["Addicted_Score", "Addiction_Category"], axis=1)
    y = df["Addiction_Category"]
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Identify feature types
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include="object").columns.tolist()
    
    # Create preprocessing pipelines
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))
    ])
    
    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ])
    
    # Create full pipeline
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    model_pipeline.fit(X_train, y_train)
    
    return model_pipeline, le

# Load local model if not using API
if not USE_API:
    model_pipeline, label_encoder = train_local_model()

# Sidebar for input
st.sidebar.markdown("<h2 class='sub-header'>📊 Input Data</h2>", unsafe_allow_html=True)

# Input fields dengan validasi
col1, col2 = st.sidebar.columns(2)

with col1:
    age = st.slider("🎂 Usia", min_value=18, max_value=24, value=20, help="Usia dalam tahun")

with col2:
    mental_health_score = st.slider("🧠 Skor Kesehatan Mental", min_value=1, max_value=10, value=6, help="Skala 1-10, dimana 10 adalah kesehatan mental terbaik")

gender = st.sidebar.selectbox(
    "👤 Jenis Kelamin",
    options=["Female", "Male", "Non-binary"],
    help="Pilih jenis kelamin Anda"
)

academic_level = st.sidebar.selectbox(
    "🎓 Tingkat Akademik",
    options=["Undergraduate", "Graduate", "Postgraduate", "High School"],
    help="Tingkat pendidikan saat ini"
)

country = st.sidebar.selectbox(
    "🌍 Negara",
    options=["Indonesia", "India", "United States", "United Kingdom", "Japan", "South Korea", "Australia", "Canada", "Germany", "France", "Brazil", "Mexico", "Italy", "Spain", "Netherlands"],
    help="Negara tempat tinggal"
)

avg_daily_usage = st.sidebar.slider(
    "⏰ Rata-rata Penggunaan Harian (jam)", 
    min_value=0.0, max_value=12.0, value=4.8, step=0.1,
    help="Berapa jam per hari Anda menggunakan media sosial?"
)

most_used_platform = st.sidebar.selectbox(
    "📱 Platform yang Paling Sering Digunakan",
    options=["Instagram", "TikTok", "Facebook", "Twitter", "Snapchat", "YouTube", "WhatsApp", "LINE", "KakaoTalk", "WeChat", "Discord", "Reddit"],
    help="Platform media sosial yang paling sering Anda gunakan"
)

affects_academic = st.sidebar.radio(
    "📚 Mempengaruhi Performa Akademik?",
    options=["Yes", "No"],
    help="Apakah penggunaan media sosial mempengaruhi performa akademik Anda?"
)

sleep_hours = st.sidebar.slider(
    "😴 Jam Tidur per Malam", 
    min_value=3.0, max_value=10.0, value=6.9, step=0.1,
    help="Berapa jam Anda tidur setiap malam?"
)

relationship_status = st.sidebar.selectbox(
    "💕 Status Hubungan",
    options=["Single", "In a relationship", "Married", "Divorced", "Complicated"],
    help="Status hubungan saat ini"
)

conflicts = st.sidebar.slider(
    "⚡ Konflik Karena Media Sosial", 
    min_value=0.0, max_value=5.0, value=3.0, step=0.1,
    help="Seberapa sering Anda mengalami konflik karena penggunaan media sosial? (0=tidak pernah, 5=sangat sering)"
)

# Function to make prediction via API
def predict_addiction_api(input_data):
    """Make prediction using the backend API"""
    url = f"{BACKEND_URL}/predict"
    
    try:
        response = requests.post(url, json=input_data, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to API: {str(e)}")
        return None

# Function to make prediction locally
def predict_addiction_local(input_data):
    """Make prediction using the local model"""
    try:
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        prediction_encoded = model_pipeline.predict(input_df)[0]
        prediction_proba = model_pipeline.predict_proba(input_df)[0]
        
        # Decode prediction
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Create probability dictionary
        prediction_probability = {
            label: float(prob) 
            for label, prob in zip(label_encoder.classes_, prediction_proba)
        }
        
        # Calculate confidence
        confidence = float(max(prediction_proba))
        
        return {
            "prediction": prediction,
            "prediction_probability": prediction_probability,
            "confidence": confidence
        }
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<h2 class='sub-header'>🔮 Prediksi Adiksi Media Sosial</h2>", unsafe_allow_html=True)
    
    # Predict button
    if st.button("🚀 Prediksi Sekarang", type="primary", use_container_width=True):
        # Prepare input data
        input_data = {
            "Age": age,
            "Gender": gender,
            "Academic_Level": academic_level,
            "Country": country,
            "Avg_Daily_Usage_Hours": avg_daily_usage,
            "Most_Used_Platform": most_used_platform,
            "Affects_Academic_Performance": affects_academic,
            "Sleep_Hours_Per_Night": sleep_hours,
            "Mental_Health_Score": mental_health_score,
            "Relationship_Status": relationship_status,
            "Conflicts_Over_Social_Media": conflicts
        }
        
        with st.spinner("🔄 Memproses prediksi..."):
            # Choose prediction method
            if USE_API:
                result = predict_addiction_api(input_data)
            else:
                result = predict_addiction_local(input_data)
            
            if result:
                prediction = result["prediction"]
                probabilities = result["prediction_probability"]
                confidence = result["confidence"]
                
                # Display prediction with styling
                if prediction == "not addicted":
                    st.markdown("""
                    <div class='prediction-box not-addicted'>
                        <p class='prediction-header'>✅ Tidak Adiksi</p>
                        <p>Selamat! Anda memiliki hubungan yang sehat dengan media sosial.</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif prediction == "slightly addicted":
                    st.markdown("""
                    <div class='prediction-box slightly-addicted'>
                        <p class='prediction-header'>⚠️ Sedikit Adiksi</p>
                        <p>Anda menunjukkan beberapa tanda adiksi media sosial ringan. Perlu perhatian.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:  # addicted
                    st.markdown("""
                    <div class='prediction-box addicted'>
                        <p class='prediction-header'>🚨 Adiksi</p>
                        <p>Anda menunjukkan tanda-tanda adiksi media sosial yang signifikan. Disarankan untuk mencari bantuan.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display confidence
                st.markdown(f"""
                <div class='metric-card'>
                    <h4>🎯 Tingkat Kepercayaan Prediksi</h4>
                    <h2>{confidence:.1%}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Display probabilities with chart
                st.subheader("📊 Distribusi Probabilitas")
                
                # Create probability dataframe
                prob_df = pd.DataFrame({
                    "Kategori": list(probabilities.keys()),
                    "Probabilitas": list(probabilities.values())
                })
                
                # Sort by probability (descending)
                prob_df = prob_df.sort_values(by="Probabilitas", ascending=True)
                
                # Create horizontal bar chart
                fig = px.bar(
                    prob_df, 
                    x="Probabilitas", 
                    y="Kategori",
                    orientation='h',
                    color="Probabilitas",
                    color_continuous_scale="RdYlGn_r",
                    title="Probabilitas untuk Setiap Kategori Adiksi"
                )
                fig.update_layout(
                    showlegend=False,
                    height=300,
                    xaxis_title="Probabilitas",
                    yaxis_title="Kategori Adiksi"
                )
                fig.update_traces(texttemplate='%{x:.1%}', textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations based on prediction
                st.subheader("💡 Rekomendasi")
                
                if prediction == "not addicted":
                    st.success("""
                    **Pertahankan kebiasaan baik Anda!**
                    - ✅ Tetap waspada terhadap perubahan pola penggunaan
                    - ✅ Jadilah contoh bagi orang lain dalam penggunaan media sosial yang sehat
                    - ✅ Lanjutkan aktivitas offline yang Anda nikmati
                    - ✅ Pertahankan keseimbangan hidup yang sehat
                    """)
                elif prediction == "slightly addicted":
                    st.warning("""
                    **Saatnya untuk lebih berhati-hati:**
                    - ⚠️ Pertimbangkan untuk mengurangi waktu penggunaan media sosial
                    - ⚠️ Tetapkan batas waktu harian untuk penggunaan media sosial
                    - ⚠️ Coba aktivitas lain yang tidak melibatkan layar
                    - ⚠️ Matikan notifikasi untuk mengurangi godaan
                    - ⚠️ Gunakan fitur "Screen Time" atau aplikasi pembatas waktu
                    """)
                else:  # addicted
                    st.error("""
                    **Tindakan segera diperlukan:**
                    - 🚨 Pertimbangkan untuk berkonsultasi dengan profesional kesehatan mental
                    - 🚨 Tetapkan jadwal detoks digital secara berkala
                    - 🚨 Gunakan aplikasi pembatas waktu layar
                    - 🚨 Cari dukungan dari teman dan keluarga
                    - 🚨 Ganti kebiasaan media sosial dengan aktivitas yang lebih bermanfaat
                    - 🚨 Pertimbangkan untuk bergabung dengan grup dukungan
                    """)

with col2:
    st.markdown("<h3>ℹ️ Informasi Model</h3>", unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class='metric-card'>
        <h4>🤖 Jenis Model</h4>
        <p>RandomForestClassifier dengan Pipeline</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class='metric-card'>
        <h4>💾 Format Model</h4>
        <p>Pickle (.pkl)</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class='metric-card'>
        <h4>📈 Total Fitur</h4>
        <h3>11</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class='metric-card'>
        <h4>🎯 Kategori Target</h4>
        <ul>
            <li>not addicted</li>
            <li>slightly addicted</li>
            <li>addicted</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Display input summary
    st.markdown("<h3>📋 Ringkasan Input</h3>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='metric-card'>
        <p><strong>Usia:</strong> {age} tahun</p>
        <p><strong>Penggunaan Harian:</strong> {avg_daily_usage} jam</p>
        <p><strong>Jam Tidur:</strong> {sleep_hours} jam</p>
        <p><strong>Kesehatan Mental:</strong> {mental_health_score}/10</p>
        <p><strong>Platform Utama:</strong> {most_used_platform}</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>© 2025 Social Media Addiction Predictor | Dibuat dengan ❤️ menggunakan Streamlit dan Pipeline ML</p>
    <p>⚠️ <em>Aplikasi ini hanya untuk tujuan edukasi dan tidak menggantikan konsultasi profesional</em></p>
    <p>🔧 <em>Mode: {"API Backend" if USE_API else "Model Lokal"}</em></p>
</div>
""", unsafe_allow_html=True)

