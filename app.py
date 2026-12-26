from pathlib import Path
import time
import joblib
import pandas as pd
import streamlit as st

# ===================== 1. KONFIGURASI =====================
st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺", layout="wide")

# Tema putih diatur langsung di sini, tanpa file config.toml
TEMA = {
    "theme.base": "light",
    "theme.primaryColor": "#e5484d",
    "theme.backgroundColor": "#ffffff",
    "theme.secondaryBackgroundColor": "#f6f7f9",
    "theme.textColor": "#1c2024",
}
if st.get_option("theme.base") != "light":
    for key, value in TEMA.items():
        st._config.set_option(key, value)
    st.rerun()

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;800&display=swap');
[data-testid="stHeader"], footer {display:none;}
.block-container {padding:.8rem 1.5rem 0; max-width:1350px;}
[data-testid="stVerticalBlock"] {gap:.45rem;}
[data-testid="stForm"] {border-radius:22px; border:1px solid #eceef2; padding:1rem 1.4rem; box-shadow:0 12px 35px -20px rgba(28,32,36,.3);}
h5 {color:#e5484d; border-bottom:2px solid #fde3e4; margin-bottom:.4rem; padding:0 0 .35rem !important;}
.head {display:flex; align-items:center; gap:18px;}
.title {font:800 1.9rem 'Plus Jakarta Sans',sans-serif; white-space:nowrap;}
.ecg {flex:1; height:30px; animation:ecg 2.4s linear infinite;
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='30'%3E%3Cpath d='M0 15H70l8-10 10 22 10-24 8 12H200' fill='none' stroke='%23e5484d' stroke-width='2'/%3E%3C/svg%3E") repeat-x;}
.note {opacity:.65; font-size:.8rem;}
.stage {position:relative; height:230px; animation:float 4s ease-in-out infinite;}
.stage.high {animation:beat 1.3s ease-in-out infinite;}
.drop {position:absolute; left:calc(50% - 85px); top:45px; width:170px; height:170px;
  border-radius:0 50% 50% 50%; transform:rotate(45deg);
  overflow:hidden; isolation:isolate;}
.inner {position:absolute; left:-38px; top:-38px; width:240px; height:240px; transform:rotate(-45deg);}
.wave {position:absolute; left:-120px; width:480px; height:480px; border-radius:43%;}
.pill {position:absolute; left:50%; top:130px; transform:translate(-50%,-50%); background:#fff;
  color:#1c2024; box-shadow:0 3px 14px rgba(0,0,0,.18); border-radius:99px; padding:4px 18px; font:800 1.8rem 'Plus Jakarta Sans',sans-serif;}
.status {border-radius:14px; padding:10px 14px; font-size:.9rem; text-align:center; border:1.5px solid transparent;}
@keyframes ecg {to {background-position:200px 0;}}
@keyframes spin {to {transform:rotate(360deg);}}
@keyframes float {50% {transform:translateY(-8px);}}
@keyframes beat {15%,45% {transform:scale(1.06);} 30%,60% {transform:scale(1);}}
@media (max-height:720px) {.stage {zoom:.82;} .title {font-size:1.5rem;}}
@media (prefers-reduced-motion:reduce) {.ecg,.stage,.wave {animation:none !important;}}
:root {color-scheme: only light;}
/* Perbaikan teks yang tertimpa */
[data-testid="stMarkdownContainer"] {margin-bottom:0 !important;}
[data-testid="stMarkdownContainer"] p:last-child {margin-bottom:0;}
/* Paksa putih walaupun laptop memakai mode gelap */
.stApp {background:#fff !important; color:#1c2024;}
.stApp p, .stApp label, .title, .note {color:#1c2024 !important;}
.stApp button[kind^="primary"] p {color:#fff !important;}
[data-testid="stSelectbox"] *, [data-testid="stNumberInput"] *,
[data-testid="stSliderTickBar"], [data-testid="stSliderTickBar"] * {color:#1c2024 !important;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"],
[data-testid="stNumberInput"] [data-baseweb="input"], [data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stNumberInput"] [role="group"], [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button {background:#f6f7f9 !important;}
[data-baseweb="popover"] *, [role="listbox"], [role="listbox"] *,
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] *
  {background-color:#fff !important; color:#1c2024 !important;}
[role="option"]:hover {background-color:#fdeced !important;}
</style>""", unsafe_allow_html=True)

st.markdown(
    '<div class="head"><div class="title">🩺 Prediksi Risiko Diabetes</div><div class="ecg"></div></div>'
    '<div class="note">Alat edukasi, bukan diagnosis medis. Model dilatih menggunakan data survei BRFSS '
    '(Amerika Serikat) dan belum divalidasi untuk populasi Indonesia.</div>',
    unsafe_allow_html=True
)


# ===================== 2. MEMUAT MODEL =====================
@st.cache_resource
def load_artifact():
    model_path = Path(__file__).parent / "model" / "model_diabetes.joblib"
    if not model_path.exists():
        st.error(f"File model tidak ditemukan: {model_path}")
        st.stop()
    return joblib.load(model_path)


art = load_artifact()

# ===================== 3. VALIDASI FITUR =====================
EXPECTED_FEATURES = [
    "HighBP", "HighChol", "Asthma", "COPD", "BMI", "Smoker", "HeartDiseaseorAttack",
    "PhysActivity", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "AgeGroup", "Education", "Income"
]

MODEL_FEATURES = art["features"]

if (len(MODEL_FEATURES) != 19 or len(set(MODEL_FEATURES)) != 19
        or set(MODEL_FEATURES) != set(EXPECTED_FEATURES)):
    st.error("Fitur model tidak sesuai dengan 19 fitur hasil RFECV.")
    st.stop()

if not hasattr(art["pipeline"], "predict_proba"):
    st.error("Model tidak mendukung prediksi probabilitas.")
    st.stop()

# ===================== 4. KATEGORI INPUT =====================
TOGGLES = {
    "HighBP": ("Tekanan darah tinggi", "Apakah memiliki tekanan darah tinggi?"),
    "HighChol": ("Kolesterol tinggi", "Apakah memiliki kolesterol tinggi?"),
    "Asthma": ("Asma", "Apakah pernah didiagnosis menderita asma?"),
    "COPD": ("PPOK (paru kronis)", "Apakah memiliki penyakit paru obstruktif kronis?"),
    "HeartDiseaseorAttack": ("Penyakit jantung",
                             "Pernah mengalami penyakit jantung koroner atau serangan jantung?"),
    "DiffWalk": ("Sulit berjalan / naik tangga", "Apakah mengalami kesulitan berjalan atau naik tangga?"),
    "Smoker": ("Perokok (min. 100 batang)", "Pernah merokok minimal 100 batang?"),
    "PhysActivity": ("Olahraga / aktif bergerak", "Melakukan aktivitas fisik dalam 30 hari terakhir?"),
    "HvyAlcoholConsump": ("Konsumsi alkohol berat", "Apakah memiliki konsumsi alkohol berat?"),
    "AnyHealthcare": ("Punya jaminan kesehatan", "Apakah memiliki jaminan kesehatan?"),
    "NoDocbcCost": ("Batal ke dokter karena biaya",
                    "Pernah tidak pergi ke dokter karena biaya dalam 12 bulan terakhir?")
}
CODE_1_2 = {"Asthma", "COPD"}  # 1 = Ya, 2 = Tidak


def numbered(labels):
    return dict(enumerate(labels, start=1))


CHOICES = {
    "Sex": ("Jenis kelamin", {0: "Perempuan", 1: "Laki-laki"}),
    "GenHlth": ("Kesehatan secara umum",
                numbered(["Sangat baik sekali", "Sangat baik", "Baik", "Cukup", "Buruk"])),
    "AgeGroup": ("Kelompok usia", numbered([
        "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
        "55-59", "60-64", "65-69", "70-74", "75-79", "80+"])),
    "Education": ("Tingkat pendidikan", numbered([
        "Tidak sekolah / TK", "Kelas 1-8", "Kelas 9-11", "Lulus SMA",
        "Kuliah 1-3 tahun", "Kuliah 4 tahun atau lebih"])),
    "Income": ("Pendapatan rumah tangga/tahun (USD)", numbered([
        "< 10 ribu", "10-15 ribu", "15-20 ribu", "20-25 ribu", "25-35 ribu", "35-50 ribu",
        "50-75 ribu", "75-100 ribu", "100-150 ribu", "150-200 ribu", "200 ribu atau lebih"]))
}

values = {}


def select(name):
    label, options = CHOICES[name]
    values[name] = st.selectbox(label, list(options), format_func=options.get)


def toggle(name):
    label, question = TOGGLES[name]
    on = st.toggle(label, help=question)
    values[name] = (1 if on else 2) if name in CODE_1_2 else int(on)


def drop(level, color, text, high=False):
    """Animasi tetes darah yang terisi sesuai probabilitas."""
    top = 205 - 205 * min(max(level, 0.06), 1.0)
    key = f"rise{time.time_ns()}"  # nama unik agar animasi diputar ulang
    pill = f'<div class="pill">{text}</div>' if text else ""
    st.markdown(
        f'<style>@keyframes {key}{{from{{top:215px}}}}</style>'
        f'<div class="stage {"high" if high else ""}">'
        f'<div class="drop" style="border:3px solid {color};box-shadow:0 0 35px -5px {color}"><div class="inner">'
        f'<div class="wave" style="background:{color};top:{top - 8:.0f}px;opacity:.4;animation:{key} 1.8s ease-out,spin 8s linear infinite"></div>'
        f'<div class="wave" style="background:{color};top:{top:.0f}px;animation:{key} 2.4s ease-out,spin 5s linear infinite"></div>'
        f'</div></div>{pill}</div>',
        unsafe_allow_html=True
    )


# ===================== 5. FORM INPUT =====================
left, right = st.columns([3, 1.15], gap="medium")

with left:
    with st.form("diabetes_prediction_form"):
        col1, col2, col3 = st.columns(3, gap="medium")

        with col1:
            st.markdown("##### Profil")
            select("Sex")
            select("AgeGroup")
            values["BMI"] = st.number_input(
                "Indeks Massa Tubuh (BMI)", min_value=12, max_value=98, value=25, step=1
            )
            select("Education")
            select("Income")

        with col2:
            st.markdown("##### Kondisi kesehatan")
            select("GenHlth")
            values["MentHlth"] = st.slider(
                "Sebulan terakhir, berapa hari Anda stres atau sedih?", 0, 30, 0,
                help="Termasuk stres, depresi, atau masalah emosi. 0 = tidak pernah, 30 = setiap hari."
            )
            values["PhysHlth"] = st.slider(
                "Sebulan terakhir, berapa hari badan Anda kurang sehat?", 0, 30, 0,
                help="Termasuk sakit atau cedera. 0 = tidak pernah, 30 = setiap hari."
            )
            for name in ["HighBP", "HighChol", "Asthma", "COPD"]:
                toggle(name)

        with col3:
            st.markdown("##### Riwayat dan gaya hidup")
            for name in ["HeartDiseaseorAttack", "DiffWalk", "Smoker", "PhysActivity",
                         "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost"]:
                toggle(name)
            st.caption("Geser ke kanan jika jawabannya **Ya**.")

        submitted = st.form_submit_button(
            "Prediksi Risiko Diabetes", type="primary", use_container_width=True
        )

# ===================== 6. HASIL PREDIKSI =====================
with right, st.container(border=True):
    if not submitted:
        drop(0.3, "#e5484d", "?")
        st.markdown(
            '<div class="status" style="border-color:rgba(229,72,77,.4)">Isi data di samping, lalu tekan '
            '<b>Prediksi Risiko Diabetes</b>.</div>',
            unsafe_allow_html=True
        )
    else:
        X = pd.DataFrame([values], columns=MODEL_FEATURES)
        score = float(art["pipeline"].predict_proba(X)[0, 1])

        # Koreksi probabilitas berdasarkan prevalensi sebelum SMOTENC
        prev = float(art["train_prevalence"])
        if not 0 < prev < 1:
            st.error("Nilai train_prevalence pada model tidak valid.")
            st.stop()

        adjusted = score * prev / (score * prev + (1 - score) * (1 - prev))
        threshold = float(art["threshold"])
        high = score >= threshold
        color = "#e5484d" if high else "#12a594"

        drop(adjusted, color, "", high)

        message = (
            "<b>Berisiko diabetes.</b><br>Disarankan melakukan pemeriksaan gula darah "
            "di fasilitas kesehatan."
            if high else
            "<b>Risiko lebih rendah.</b><br>Hasil ini tidak menyingkirkan kemungkinan diabetes."
        )
        st.markdown(f'<div class="status" style="border-color:{color};background:{color}14">{message}</div>', unsafe_allow_html=True)
        st.caption(
            f"Ini hanya perkiraan dari komputer, bukan diagnosis. BMI Anda: {values['BMI']}."
        )
        st.caption(
            f"Model: {art['model_name']}, 19 fitur (RFECV), threshold {threshold:.2f}."
        )