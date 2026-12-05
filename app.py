"""Jalankan: python -m streamlit run app.py"""
from pathlib import Path
import hashlib
import json
import logging
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd
import streamlit as st

from prediksi import InputError, ModelError, LABELS, load_bundle, prepare_image, predict_scores

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Kenali Bunga | Javier & Andi", page_icon="🌷", layout="wide")
st.markdown("""
<style>
.stApp { background: #faf9f5; }
.block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 2.4rem; }
h1, h2, h3 { color: #244c3a; }
h1 { font-family: Georgia, serif; font-weight: 500; }
[data-testid="stMetricValue"] { color: #244c3a; }
[data-testid="stSidebar"] { background: #eff2e9; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle(ROOT / "model/model.keras", ROOT / "model/metadata_model.json")


def main():
    st.caption("FINAL PROJECT PEMBELAJARAN MESIN · JAVIER & ANDI")
    st.title("Kenali bunga di fotomu")
    st.write("Unggah foto untuk mengenali **daisy, dandelion, mawar, bunga matahari, atau tulip**.")
    with st.sidebar:
        st.header("Cara menggunakan")
        st.write("1. Unggah foto atau pilih contoh.\n2. Klik **Kenali bunga**.\n3. Lihat prediksi dan skor tiap kelas.")
        st.divider()
        st.caption("Javier Bhagawanta & Andi Tri Hanggoro Pamungkas\n\nInformatika · Universitas Muhammadiyah Malang")
        with st.expander("Tentang model penelitian"):
            st.write("MobileNetV2 tanpa augmentasi (S3), dipilih berdasarkan macro-F1 validasi.")
            st.write("**Hasil Colab pada 551 foto uji:** accuracy 91,11% dan macro-F1 0,9083.")
            st.caption("Angka evaluasi tersebut berbeda dari skor prediksi satu foto. Model mengenali lima kelas dan belum memiliki kelas bukan bunga.")

    mode = st.radio("Sumber gambar", ["Unggah foto", "Contoh data uji"], horizontal=True)
    data = None
    name = ""
    actual = None
    if mode == "Unggah foto":
        uploaded = st.file_uploader("Pilih foto JPG atau PNG", type=["jpg", "jpeg", "png"],
                                    help="Maksimal 10 MB dan 20 megapiksel. Foto diproses oleh aplikasi untuk prediksi.")
        if uploaded is not None:
            data, name = uploaded.getvalue(), uploaded.name
    else:
        examples = json.loads((ROOT / "contoh/daftar_contoh.json").read_text(encoding="utf-8"))
        index = st.selectbox("Pilih foto contoh", range(len(examples)),
                             format_func=lambda i: f"Contoh {i + 1} · {examples[i]['label_asli']}")
        example = examples[index]
        data = (ROOT / "contoh" / example["nama_file"]).read_bytes()
        name, actual = example["nama_file"], example["label_asli"]

    left, right = st.columns([1, 1.1], gap="large")
    if data is None:
        with left:
            st.info("Pilih foto di atas untuk memulai. Kamu juga bisa mencoba foto dari data uji.")
        with right:
            st.subheader("Hasil pengenalan")
            st.caption("Prediksi akan muncul setelah foto diproses.")
        return

    try:
        batch, preview = prepare_image(data)
    except InputError as exc:
        st.error(str(exc))
        return
    except ImportError:
        st.error("Dependensi belum lengkap. Jalankan instalasi sesuai PANDUAN.md.")
        return
    digest = hashlib.sha256(data).hexdigest()
    with left:
        st.subheader("Foto yang diperiksa")
        st.image(preview, width="stretch")
        st.caption(name)
        if actual:
            st.caption(f"Label asli pada data uji: {actual}.")

    with right:
        st.subheader("Hasil pengenalan")
        if st.button("Kenali bunga", type="primary", width="stretch"):
            try:
                with st.spinner("Sedang mengenali foto…"):
                    bundle = get_bundle()
                    scores = predict_scores(bundle, batch)
                st.session_state["hasil"] = {"sha256": digest, "skor": scores.tolist()}
            except (ModelError, ImportError) as exc:
                logging.exception("Gagal memuat model atau melakukan inferensi")
                st.error(str(exc) if isinstance(exc, ModelError) else "Dependensi belum lengkap. Jalankan instalasi sesuai PANDUAN.md.")
                return
            except Exception:
                logging.exception("Kesalahan saat inferensi")
                st.error("Prediksi belum berhasil. Periksa terminal, lalu coba jalankan ulang aplikasi.")
                return
        saved = st.session_state.get("hasil")
        if not saved or saved["sha256"] != digest:
            st.caption("Foto sudah siap. Klik tombol untuk melihat prediksinya.")
        else:
            scores = saved["skor"]
            best = max(range(len(scores)), key=scores.__getitem__)
            st.metric("Prediksi jenis bunga", LABELS[best])
            st.write(f"**Skor model: {scores[best] * 100:.2f}%**".replace(".", ","))
            table = pd.DataFrame({"Jenis bunga": LABELS, "Skor (%)": [100 * s for s in scores]})
            table = table.sort_values("Skor (%)", ascending=False, ignore_index=True)
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Skor (%)": st.column_config.ProgressColumn(
                             "Skor (%)", min_value=0, max_value=100, format="%.2f%%")})
            st.caption("Skor menunjukkan keluaran softmax model; skor tinggi tetap dapat menghasilkan prediksi yang keliru.")
            if actual:
                if LABELS[best] == actual:
                    st.success("Prediksi sesuai dengan label asli foto contoh.")
                else:
                    st.warning(f"Pada contoh ini prediksi keliru. Label aslinya {actual}.")
            payload = {"nama_file": name, "skenario": "S3", "prediksi": LABELS[best],
                       "skor_softmax": dict(zip(LABELS, scores))}
            st.download_button("Unduh hasil prediksi", json.dumps(payload, ensure_ascii=False, indent=2),
                               file_name="hasil_prediksi_bunga.json", mime="application/json")
    st.caption("Aplikasi selalu memilih satu dari lima kelas. Gunakan foto bunga dengan objek yang terlihat jelas.")
    if mode == "Contoh data uji":
        with st.expander("Sumber foto contoh"):
            st.write("Foto berasal dari TF Flowers, berlisensi [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Foto ditampilkan utuh; identitas pencipta tersedia pada setiap tautan.")
            for i, ex in enumerate(examples):
                st.markdown(f"{i + 1}. [{ex['fotografer']}]({ex['url']})")


if __name__ == "__main__":
    main()
