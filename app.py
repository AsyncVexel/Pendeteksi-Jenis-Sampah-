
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
# DESAIN
# =================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f9f5;
}

.main-title {
    text-align: center;
    color: #16834a;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #607568;
}

div.stButton > button {
    background-color: #16834a;
    color: white;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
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
