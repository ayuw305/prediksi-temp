import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Prediksi Suhu Besok",
    page_icon="🌡️",
    layout="wide"
)

# ==========================================
# LOAD MODEL & SCALER
# ==========================================
@st.cache_resource
def load_resources():
    try:
        model = tf.keras.models.load_model('model_suhu.h5', compile=False)
        scaler = joblib.load('scaler_suhu.save')
        return model, scaler
    except:
        return None, None

model, scaler = load_resources()
if model is None:
    st.error("⚠️ File model tidak ditemukan! Pastikan 'model_suhu.h5' dan 'scaler_suhu.save' ada di folder model.")
    st.stop()

# ==========================================
# JUDUL
# ==========================================
st.title("🌡️ Prediksi Suhu Besok")
st.markdown("Masukkan data 7 hari terakhir dengan lengkap:")

# ==========================================
# TABEL INPUT DATA 7 HARI x 4 FITUR
# ==========================================
default_data = {
    "Suhu (°C)": [30.0]*7,
    "Kelembaban (%)": [70.0]*7,
    "Kecepatan Angin (m/s)": [3.0]*7,
    "Tekanan (hPa)": [1010.0]*7
}
df_input = pd.DataFrame(default_data, index=[f"Hari {i}" for i in range(1,8)])
edited_df = st.data_editor(
    df_input,
    num_rows="dynamic",
    use_container_width=True
)

st.markdown("---")

# ==========================================
# TOMBOL PREDIKSI DAN HASIL
# ==========================================
col1, col2 = st.columns([1,2])

with col1:
    if st.button("✅ Prediksi Suhu Besok"):
        try:
            # Ambil data input
            sequence_np = edited_df.to_numpy().astype(float)
            sequence_scaled = scaler.transform(sequence_np)
            final_input = sequence_scaled.reshape(1, 7, 4)
            prediction_scaled = model.predict(final_input, verbose=0)

            # Inverse transform hanya suhu
            dummy = np.zeros((1,4))
            dummy[0,0] = prediction_scaled[0,0]
            prediction_actual = scaler.inverse_transform(dummy)
            result = prediction_actual[0,0]

            st.session_state['result'] = result

        except Exception as e:
            st.error(f"Terjadi kesalahan: {str(e)}")

with col2:
    if 'result' in st.session_state:
        st.success(f"🌞 Prediksi Suhu Besok: **{st.session_state['result']:.2f} °C**")
        st.info("Data 7 hari terakhir telah digunakan untuk prediksi.")
