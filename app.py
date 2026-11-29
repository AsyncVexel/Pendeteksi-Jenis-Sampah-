
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd

from PIL import Image
from datetime import datetime

# =================================
# KONFIGURASI HALAMAN
# =================================

st.set_page_config(
    page_title="ECO-SMART AI",
    page_icon="♻️",
    layout="wide"
)

# =================================

# ==========================================

# ==========================================
# DESAIN ECO-SMART AI - FINAL HIGH CONTRAST
# ==========================================

st.markdown("""
<style>

/* BACKGROUND UTAMA */
.stApp {
    background-color: #F4F9F5 !important;
}

/* WARNA TEKS UMUM */
.stApp p,
.stApp span,
.stApp label,
.stApp li {
    color: #183B2A !important;
}

/* JUDUL */
h1 {
    color: #087A45 !important;
    font-weight: 800 !important;
}

h2, h3, h4 {
    color: #126B40 !important;
    font-weight: 700 !important;
}

/* TEKS MARKDOWN */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #294B38 !important;
    font-size: 16px !important;
}

/* JUDUL WIDGET */
[data-testid="stWidgetLabel"] p {
    color: #183B2A !important;
    font-weight: 700 !important;
}

/* KOTAK UPLOAD */
[data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    border: 2px dashed #29945B !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small {
    color: #183B2A !important;
}

/* TOMBOL UPLOAD */
[data-testid="stFileUploader"] button {
    background-color: #16834A !important;
    color: #FFFFFF !important;
    border: none !important;
}

[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

/* KOTAK HASIL DETEKSI DAN NOTIFIKASI */
[data-testid="stAlert"] {
    background-color: #E5F4E9 !important;
    border: 1px solid #A6D5B4 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #183B2A !important;
}

/* TOMBOL UTAMA */
.stButton > button {
    background-color: #16834A !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: bold !important;
    padding: 12px !important;
}

.stButton > button:hover {
    background-color: #086637 !important;
    color: #FFFFFF !important;
}

/* METRIK */
[data-testid="stMetricValue"] {
    color: #087A45 !important;
    font-weight: bold !important;
}

[data-testid="stMetricLabel"] {
    color: #294B38 !important;
}

/* TABEL */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
}

/* FOOTER */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



st.markdown(
    '<div class="main-title">♻️ ECO-SMART AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Aplikasi Deteksi Sampah '
    'Organik dan Nonorganik Berbasis AI</div>',
    unsafe_allow_html=True
)

st.divider()

# =================================
# MEMUAT MODEL
# =================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model_sampah.keras",
        compile=False
    )

@st.cache_data
def load_labels():
    with open("labels.json", "r") as f:
        return json.load(f)

try:
    model = load_model()
    labels = load_labels()
except Exception as e:
    st.error(f"Gagal memuat model AI: {e}")
    st.stop()

# =================================
# RIWAYAT DETEKSI
# =================================

if "history" not in st.session_state:
    st.session_state.history = []

# =================================
# INPUT GAMBAR
# =================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("📸 Upload Gambar")

    uploaded_file = st.file_uploader(
        "Pilih foto sampah",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Gambar yang diunggah",
            use_container_width=True
        )

with col2:

    st.subheader("🔍 Hasil Deteksi")

    if uploaded_file:

        if st.button("MULAI DETEKSI"):

            image_input = image.resize((224, 224))

            array = np.array(
                image_input,
                dtype=np.float32
            )

            array = np.expand_dims(array, axis=0)

            # Model sudah memiliki Rescaling layer
            prediction = model.predict(
                array,
                verbose=0
            )[0]

            index = int(np.argmax(prediction))

            kategori = labels[index]
            confidence = float(prediction[index])

            if confidence < 0.60:
                st.warning(
                    "Prediksi belum meyakinkan. "
                    "Silakan coba foto yang lebih jelas."
                )
            elif kategori == "Organik":
                st.success("🌱 SAMPAH ORGANIK")
                st.info(
                    "Saran: Pisahkan sampah organik "
                    "dan pertimbangkan pengolahan menjadi kompos."
                )
            else:
                st.success("♻️ SAMPAH NONORGANIK")
                st.info(
                    "Saran: Pisahkan berdasarkan bahan "
                    "dan periksa kemungkinan daur ulang."
                )

            st.metric(
                "Skor Prediksi",
                f"{confidence * 100:.2f}%"
            )

            st.subheader("Probabilitas Kategori")

            st.bar_chart({
                labels[i]: float(prediction[i])
                for i in range(len(labels))
            })

            st.session_state.history.append({
                "Waktu": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Kategori": kategori,
                "Skor": f"{confidence * 100:.2f}%"
            })

    else:
        st.info("Silakan unggah gambar terlebih dahulu.")

# =================================
# RIWAYAT
# =================================

st.divider()

st.subheader("🕒 Riwayat Deteksi")

if st.session_state.history:

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        df,
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Riwayat CSV",
        data=csv,
        file_name="riwayat_deteksi.csv",
        mime="text/csv"
    )

else:
    st.info("Belum ada riwayat deteksi.")

# =================================
# FOOTER
# =================================

st.divider()

st.markdown("""
<div style="text-align:center;color:gray;">
    <b>ECO-SMART AI</b><br>
    Artificial Intelligence for a Cleaner Environment ♻️
</div>
""", unsafe_allow_html=True)
