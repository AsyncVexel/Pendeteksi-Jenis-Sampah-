
import gradio as gr
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Memuat model dan label
model = tf.keras.models.load_model("model_sampah.keras")

with open("labels.json", "r") as f:
    labels = json.load(f)

def deteksi_sampah(image):
    if image is None:
        return None, "Silakan unggah gambar sampah terlebih dahulu."

    image = image.convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    # Normalisasi sudah terdapat di dalam model
    prediction = model.predict(img_array, verbose=0)[0]

    hasil = {
        labels[i]: float(prediction[i])
        for i in range(len(labels))
    }

    index = int(np.argmax(prediction))
    kategori = labels[index]
    confidence = float(prediction[index]) * 100

    if confidence < 60:
        saran = (
            "Hasil prediksi belum meyakinkan. "
            "Coba gunakan foto yang lebih jelas."
        )
    elif kategori.lower() == "organik":
        saran = (
            "Saran: Pisahkan sampah organik. "
            "Beberapa jenisnya dapat diolah menjadi kompos."
        )
    else:
        saran = (
            "Saran: Pisahkan sampah nonorganik. "
            "Periksa apakah bahan tersebut dapat digunakan kembali "
            "atau didaur ulang."
        )

    keterangan = (
        f"### Hasil Deteksi: {kategori}\n"
        f"**Skor prediksi: {confidence:.2f}%**\n\n"
        f"{saran}"
    )

    return hasil, keterangan


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🌱 ECO-SMART AI
        ### Aplikasi Deteksi Sampah Berbasis Artificial Intelligence

        Unggah gambar untuk mengetahui kategori sampah.
        """
    )

    with gr.Row():
        with gr.Column():
            gambar = gr.Image(
                type="pil",
                label="Unggah Gambar Sampah"
            )
            tombol = gr.Button("🔍 Deteksi Sampah", variant="primary")

        with gr.Column():
            hasil = gr.Label(
                label="Hasil Klasifikasi",
                num_top_classes=2
            )
            saran = gr.Markdown(label="Informasi")

    tombol.click(
        fn=deteksi_sampah,
        inputs=gambar,
        outputs=[hasil, saran]
    )

    gr.Markdown(
        """
        ---
        **ECO-SMART AI** | Proyek Klasifikasi Sampah
        """
    )

if __name__ == "__main__":
    demo.launch()
