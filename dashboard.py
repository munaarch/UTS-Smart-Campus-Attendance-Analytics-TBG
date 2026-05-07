import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# Konfigurasi Halaman
st.set_page_config(page_title="Smart Campus Dashboard", layout="wide")
st.title("Smart Campus Attendance Analytics 🎓")
st.markdown("**Nama:** Muna Rahimatul 'Olya | **NIM:** 230104040081")
st.markdown("_Project UTS Mata Kuliah Teknologi Big Data_")
st.write("---")

# Absolute path ke folder output
base_dir = os.path.abspath(os.getcwd())
path_total = os.path.join(base_dir, "output", "attendance_total")
path_time = os.path.join(base_dir, "output", "attendance_time")
path_ml = os.path.join(base_dir, "output", "ml_attendance")

# Fungsi membaca Parquet
@st.cache_data
def load_data():
    try:
        df_total = pd.read_parquet(path_total)
        df_time = pd.read_parquet(path_time)
        df_ml = pd.read_parquet(path_ml)
        return df_total, df_time, df_ml
    except Exception as e:
        st.error(f"Data Parquet belum ditemukan! Pastikan sudah menjalankan pipeline.py. Error: {e}")
        return None, None, None

df_total, df_time, df_ml = load_data()

if df_total is not None:
    # --- SIDEBAR FILTER ---
    st.sidebar.header("Filter Dashboard")
    buildings = df_total['building'].unique().tolist()
    buildings.insert(0, "Semua Gedung")
    selected_building = st.sidebar.selectbox("Pilih Gedung", buildings)

    # --- FILTERING DATA ---
    if selected_building != "Semua Gedung":
        df_total_filtered = df_total[df_total['building'] == selected_building]
        df_time_filtered = df_time[df_time['building'] == selected_building]
    else:
        df_total_filtered = df_total
        df_time_filtered = df_time

    # --- KPI TOTAL MAHASISWA ---
    st.subheader("Key Performance Indicators (KPI)")
    total_mhs = int(df_total_filtered['total_attendance'].sum())
    st.metric(label=f"Total Kehadiran Mahasiswa ({selected_building})", value=f"{total_mhs:,} Orang")

    st.markdown("---")

    # --- GRAFIK TREN KEHADIRAN (20 MENIT) ---
    st.subheader("Tren Kehadiran (Per 20 Menit)")
    df_time_filtered = df_time_filtered.sort_values(by='window_start')
    fig_trend = px.line(
        df_time_filtered, 
        x='window_start', 
        y='attendance_count', 
        color='building' if selected_building == "Semua Gedung" else None,
        markers=True,
        title="Tren Kehadiran Mahasiswa per 20 Menit",
        labels={'window_start': 'Waktu', 'attendance_count': 'Jumlah Mahasiswa'}
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")

    # --- PREDIKSI KEPADATAN (MACHINE LEARNING) ---
    st.subheader("Prediksi Kepadatan Kampus (Berdasarkan Jam)")
    
    X = df_ml[['hour']] 
    y = df_ml['attendance_count']

    model = LinearRegression()
    model.fit(X, y)

    future_hours = pd.DataFrame({'hour': np.arange(0, 24)})
    predictions = model.predict(future_hours)
    
    df_pred = future_hours.copy()
    df_pred['predicted_attendance'] = [max(0, int(p)) for p in predictions] 

    fig_pred = px.bar(
        df_pred, 
        x='hour', 
        y='predicted_attendance',
        title="Hasil Prediksi Kepadatan Kampus per Jam",
        labels={'hour': 'Jam (0-23)', 'predicted_attendance': 'Prediksi Jumlah Mahasiswa'},
        text_auto=True
    )
    st.plotly_chart(fig_pred, use_container_width=True)
    
    st.info("💡 **Analisis Jam Sibuk**: Jam dengan bar tertinggi pada grafik di atas memprediksikan puncak kepadatan kampus.")