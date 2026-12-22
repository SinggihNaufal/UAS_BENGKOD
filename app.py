from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "model_terbaik.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Prediksi Keinginan Pindah Kerja")
st.caption("Aplikasi sederhana untuk memprediksi potensi peserta pelatihan mencari pekerjaan baru.")

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        indeks_kota = st.number_input("Indeks Pembangunan Kota (0-1)", 0.0, 1.0, 0.85, step=0.01)
        lama_pengalaman = st.number_input("Lama Pengalaman (thn; 0=<1, 21=>20)", 0.0, 21.0, 5.0, step=1.0)
        jeda_pindah = st.number_input("Jeda Pindah Kerja (thn; 0=Belum, 5=>4)", 0.0, 5.0, 1.0, step=1.0)
        jam_pelatihan = st.number_input("Jam Pelatihan (jam)", 0.0, 350.0, 50.0, step=1.0)
        skor_tes = st.number_input("Skor Tes Awal (0-100)", 0.0, 100.0, 65.0, step=1.0)
        skor_kepuasan = st.number_input("Skor Kepuasan Kerja (0-100)", 0.0, 100.0, 65.0, step=1.0)
        kenaikan_gaji = st.number_input("Persentase Kenaikan Gaji (%)", 0.0, 30.0, 10.0, step=0.5)
        jarak_kantor = st.number_input("Jarak Rumah ke Kantor (km)", 0.0, 100.0, 20.0, step=1.0)

    with col2:
        jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan", "Lainnya", "Tidak Diketahui"])
        pengalaman_relevan = st.selectbox("Pengalaman Relevan", ["Ada", "Tidak ada"])
        status_kuliah = st.selectbox("Status Kuliah", ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu", "Tidak Diketahui"])
        pendidikan = st.selectbox("Pendidikan", ["S1", "S2", "S3", "SMA", "SD", "Tidak Diketahui"])
        jurusan = st.selectbox("Jurusan", ["STEM", "Humaniora", "Bisnis", "Seni", "Lainnya", "Tanpa jurusan", "Tidak Diketahui"])
        ukuran_perusahaan = st.selectbox(
            "Ukuran Perusahaan",
            ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "Tidak Diketahui"],
        )
        tipe_perusahaan = st.selectbox(
            "Tipe Perusahaan",
            ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya", "Tidak Diketahui"],
        )
        akses_linkedin = st.selectbox("Akses Lamaran LinkedIn", ["Tidak Pernah", "Kadang", "Sering"])

    submit = st.form_submit_button("Prediksi Sekarang", use_container_width=True)

if submit:
    data_input = pd.DataFrame([{
        "indeks_pembangunan_kota": indeks_kota,
        "jenis_kelamin": jenis_kelamin,
        "pengalaman_relevan": pengalaman_relevan,
        "status_kuliah": status_kuliah,
        "pendidikan": pendidikan,
        "jurusan": jurusan,
        "lama_pengalaman_thn": lama_pengalaman,
        "ukuran_perusahaan": ukuran_perusahaan,
        "tipe_perusahaan": tipe_perusahaan,
        "jeda_pindah_kerja_thn": jeda_pindah,
        "jam_pelatihan": jam_pelatihan,
        "skor_tes_awal": skor_tes,
        "skor_kepuasan_kerja": skor_kepuasan,
        "persentase_kenaikan_gaji": kenaikan_gaji,
        "jarak_rumah_ke_kantor_km": jarak_kantor,
        "akses_lamaran_linkedin": akses_linkedin,
    }])

    pred = int(model.predict(data_input)[0])
    prob = float(model.predict_proba(data_input)[0][1])

    st.subheader("Hasil Prediksi")
    if pred == 1:
        st.warning(f"Peserta **BERPOTENSI INGIN PINDAH KERJA** (Probabilitas: {prob:.1%})")
    else:
        st.success(f"Peserta **TIDAK INGIN PINDAH KERJA** (Probabilitas pindah: {prob:.1%})")
    st.progress(min(max(prob, 0.0), 1.0))

with st.expander("Visualisasi Faktor Paling Berpengaruh (Top 10)"):
    st.write(
        "Model terbaik adalah **Random Forest (Tuned)** yang dibungkus dalam Pipeline preprocessing & SMOTE lengkap."
    )
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in model.named_steps["prep"].get_feature_names_out()]
    imp_df = (
        pd.DataFrame({"Fitur": feat_names, "Importance": model.named_steps["clf"].feature_importances_})
        .sort_values("Importance", ascending=False)
        .head(10)
        .sort_values("Importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(imp_df["Fitur"], imp_df["Importance"], color="#4C72B0")
    ax.set_title("Top 10 Fitur Paling Berpengaruh")
    ax.set_xlabel("Nilai Importance")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with st.expander("Keterangan 16 Fitur Input"):
    st.table(pd.DataFrame([
        ("indeks_pembangunan_kota", "Indeks pembangunan kota tempat tinggal (0-1)"),
        ("lama_pengalaman_thn", "Total lama pengalaman kerja (0 = <1 thn, 21 = >20 thn)"),
        ("jeda_pindah_kerja_thn", "Selisih tahun pindah kerja (0 = Belum pernah, 5 = >4 thn)"),
        ("jam_pelatihan", "Total jam pelatihan yang diselesaikan"),
        ("skor_tes_awal", "Skor tes awal peserta (0-100)"),
        ("skor_kepuasan_kerja", "Skor kepuasan terhadap pekerjaan saat ini (0-100)"),
        ("persentase_kenaikan_gaji", "Persentase kenaikan gaji terakhir (%)"),
        ("jarak_rumah_ke_kantor_km", "Jarak dari rumah ke tempat kerja (km)"),
        ("jenis_kelamin", "Jenis kelamin peserta"),
        ("pengalaman_relevan", "Apakah memiliki pengalaman di bidang terkait"),
        ("status_kuliah", "Status perkuliahan peserta saat ini"),
        ("pendidikan", "Jenjang pendidikan terakhir"),
        ("jurusan", "Bidang jurusan pendidikan"),
        ("ukuran_perusahaan", "Jumlah karyawan di perusahaan saat ini"),
        ("tipe_perusahaan", "Jenis perusahaan tempat bekerja saat ini"),
        ("akses_lamaran_linkedin", "Frekuensi membuka lamaran kerja di LinkedIn"),
    ], columns=["Fitur", "Keterangan"]))
