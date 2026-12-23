
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

from pathlib import Path
from transformers import AutoTokenizer, AutoModel


# =====================================
# 1. KONFIGURASI
# =====================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "campus_quality_model"

DATA_PATH = BASE_DIR / "Data_Evaluasi_Mutu_Layanan_Kampus_semua_tambahan.csv"
LOGO_PATH = BASE_DIR / "logo_uin.png"

MODEL_NAME = "indobenchmark/indobert-base-p1"

ASPECT_NAMES = [
    "Sarana dan Prasarana",
    "Kebersihan dan Lingkungan",
    "Pelayanan Keamanan dan Ketertiban",
    "Pelayanan Akademik"
]

SENTIMENT_NAMES = ["Negatif", "Netral", "Positif"]

st.set_page_config(
    page_title="Campus Quality Evaluation",
    page_icon="🎓",
    layout="wide"
)


# =====================================
# 2. DESAIN APLIKASI
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #F8F8F2;
    color: #18392D;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* NAVIGASI */

div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 7px !important;
    width: 100%;
}

div[role="radiogroup"] label {
    background-color: #E1EDE4 !important;
    border: 1px solid #A8C9B3 !important;
    border-radius: 8px !important;
    padding: 9px 12px !important;
    color: #164B36 !important;
    font-weight: 700 !important;
}

div[role="radiogroup"] label p {
    color: #164B36 !important;
    font-size: 12px !important;
    font-weight: 700 !important;
}

div[role="radiogroup"] label:has(input:checked) {
    background-color: #006B45 !important;
    border: 1px solid #006B45 !important;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: white !important;
}

div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* JUDUL */

h1, h2, h3 {
    color: #006B45 !important;
}

/* KARTU UMUM */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border-radius: 14px !important;
    border: 1px solid #D5E5D9 !important;
}

/* TOMBOL */

div.stButton > button {
    background-color: #006B45;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #0B4937;
    color: white;
}

/* INPUT ULASAN */

div[data-testid="stTextArea"] {
    position: relative;
    z-index: 10;
    width: 100%;
}

div[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #18392D !important;
    border-radius: 10px !important;
    border: 1px solid #A8C9B3 !important;
    cursor: text !important;
    pointer-events: auto !important;
    opacity: 1 !important;
    position: relative;
    z-index: 11;
}

div[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #006B45 !important;
    box-shadow: 0 0 0 1px #006B45 !important;
}

/* METRIK UMUM */

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #D5E5D9 !important;
}

/* FOOTER */

.footer-text {
    color: #718075 !important;
    text-align: center;
    font-size: 12px;
}

/* =================================
   PERBAIKAN WARNA STATISTIK
   ================================= */

/* Semua tulisan dalam kartu metrik */

[data-testid="stMetric"] *,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #18392D !important;
}

/* Tulisan dalam kartu statistik */

[data-testid="stVerticalBlockBorderWrapper"] *,
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span,
[data-testid="stVerticalBlockBorderWrapper"] strong,
[data-testid="stVerticalBlockBorderWrapper"] h1,
[data-testid="stVerticalBlockBorderWrapper"] h2,
[data-testid="stVerticalBlockBorderWrapper"] h3,
[data-testid="stVerticalBlockBorderWrapper"] h4 {
    color: #18392D !important;
}

/* Judul kartu statistik */

[data-testid="stVerticalBlockBorderWrapper"] h2,
[data-testid="stVerticalBlockBorderWrapper"] h3 {
    color: #006B45 !important;
}

/* Keterangan statistik */

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #52665A !important;
}

/* Tulisan informasi */

[data-testid="stAlert"] *,
[data-testid="stAlert"] p {
    color: #18392D !important;
}

/* Tulisan pada chart */

[data-testid="stArrowVegaLiteChart"],
[data-testid="stVegaLiteChart"] {
    background-color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. MEMBACA DATA
# =====================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            DATA_PATH,
            encoding="utf-8-sig"
        )

    except pd.errors.EmptyDataError:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    required_columns = [
        "Aspek",
        "Ulasan",
        "Sentimen"
    ]

    if not all(col in df.columns for col in required_columns):
        return pd.DataFrame()

    df["Aspek"] = df["Aspek"].ffill()
    df["Aspek"] = df["Aspek"].astype(str).str.strip()

    aspect_aliases = {
        "Kebersihan & Lingkungan":
            "Kebersihan dan Lingkungan",

        "Pelayanan Keamanan & Ketertiban":
            "Pelayanan Keamanan dan Ketertiban",

        "Keamanan dan Ketertiban":
            "Pelayanan Keamanan dan Ketertiban"
    }

    df["Aspek"] = df["Aspek"].replace(aspect_aliases)

    df["Sentimen"] = (
        df["Sentimen"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    df["Ulasan"] = (
        df["Ulasan"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df["Ulasan"].ne("")
        & df["Ulasan"].ne("nan")
        & df["Aspek"].isin(ASPECT_NAMES)
        & df["Sentimen"].isin(SENTIMENT_NAMES)
    ]

    return df.reset_index(drop=True)


df = load_data()


# =====================================
# 4. ARSITEKTUR MODEL INDOBERT
# =====================================

class IndoBERTMultiTask(nn.Module):

    def __init__(
        self,
        model_name,
        num_aspects=4,
        num_sentiments=3
    ):

        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)

        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(0.3)

        self.aspect_classifier = nn.Linear(
            hidden_size,
            num_aspects
        )

        self.sentiment_classifier = nn.Linear(
            hidden_size,
            num_sentiments
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = outputs.last_hidden_state[:, 0, :]

        pooled_output = self.dropout(pooled_output)

        aspect_logits = self.aspect_classifier(pooled_output)

        sentiment_logits = self.sentiment_classifier(pooled_output)

        return aspect_logits, sentiment_logits


# =====================================
# 5. MEMUAT MODEL
# =====================================

@st.cache_resource
def load_model():

    weights_path = MODEL_DIR / "model_weights.pth"

    if not weights_path.exists():
        raise FileNotFoundError(
            "File model_weights.pth tidak ditemukan."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR)
    )

    device = torch.device("cpu")

    model = IndoBERTMultiTask(MODEL_NAME)

    weights = torch.load(
        weights_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(weights)

    model.to(device)
    model.eval()

    return tokenizer, model, device


# =====================================
# 6. FUNGSI PREDIKSI
# =====================================

def predict_review(text, tokenizer, model, device):

    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        aspect_logits, sentiment_logits = model(
            input_ids,
            attention_mask
        )

        aspect_probs = F.softmax(aspect_logits, dim=1)
        sentiment_probs = F.softmax(sentiment_logits, dim=1)

        aspect_id = torch.argmax(
            aspect_probs,
            dim=1
        ).item()

        sentiment_id = torch.argmax(
            sentiment_probs,
            dim=1
        ).item()

    return {
        "aspek": ASPECT_NAMES[aspect_id],
        "sentimen": SENTIMENT_NAMES[sentiment_id],
        "confidence_aspek": aspect_probs[0][aspect_id].item(),
        "confidence_sentimen": sentiment_probs[0][sentiment_id].item()
    }


# =====================================
# 7. HEADER DAN NAVIGASI
# =====================================

col_logo, col_title, col_menu = st.columns(
    [0.8, 3.2, 5],
    vertical_alignment="center"
)

with col_logo:

    if LOGO_PATH.exists():

        st.image(
            str(LOGO_PATH),
            width=75
        )

    else:

        st.markdown("## 🎓")


with col_title:

    st.markdown("**CAMPUS QUALITY**")
    st.caption("Evaluation Agent")


with col_menu:

    menu = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Analisis Ulasan",
            "Riwayat Ulasan",
            "Statistik Evaluasi"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# =====================================
# 8. HALAMAN BERANDA
# =====================================

if menu == "Beranda":

    st.title("Selamat Datang!")

    st.caption(
        "Campus Quality Evaluation & Aspect-Based Sentiment Agent"
    )

    st.divider()

    st.header("Tentang Kampus")

    with st.container(border=True):

        st.subheader(
            "Universitas Islam Negeri Sunan Gunung Djati Bandung"
        )

        st.write(
            "UIN Sunan Gunung Djati Bandung merupakan perguruan tinggi "
            "Islam negeri yang berlokasi di Kota Bandung, Jawa Barat. "
            "Universitas ini menyelenggarakan pendidikan tinggi dalam "
            "bidang keislaman serta berbagai bidang ilmu umum."
        )

        st.write(
            "Melalui platform ini, ulasan mengenai layanan kampus "
            "dianalisis untuk memperoleh gambaran mengenai aspek "
            "pelayanan dan sentimen yang disampaikan."
        )

    st.header("Tujuan Sistem")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("🔎 Analisis Aspek")

            st.write(
                "Mengidentifikasi aspek layanan kampus "
                "yang dibahas dalam sebuah ulasan."
            )

    with col2:

        with st.container(border=True):

            st.subheader("💬 Analisis Sentimen")

            st.write(
                "Mengklasifikasikan ulasan menjadi "
                "sentimen positif, negatif, dan netral."
            )

    st.header("Aspek Evaluasi")

    aspect_descriptions = {
        "Sarana dan Prasarana":
            "Evaluasi fasilitas dan infrastruktur kampus.",

        "Kebersihan dan Lingkungan":
            "Evaluasi kebersihan serta kondisi lingkungan kampus.",

        "Pelayanan Keamanan dan Ketertiban":
            "Evaluasi keamanan dan ketertiban lingkungan kampus.",

        "Pelayanan Akademik":
            "Evaluasi pelayanan administrasi dan akademik."
    }

    for i, aspect in enumerate(ASPECT_NAMES, start=1):

        with st.container(border=True):

            st.markdown(f"**{i}. {aspect}**")
            st.caption(aspect_descriptions[aspect])

    st.info(
        "Pilih menu Analisis Ulasan untuk mencoba model IndoBERT "
        "dalam menganalisis ulasan kampus."
    )


# =====================================
# 9. HALAMAN ANALISIS ULASAN
# =====================================

elif menu == "Analisis Ulasan":

    st.title("Analisis Ulasan Kampus")

    st.caption(
        "Masukkan ulasan untuk mengetahui aspek layanan "
        "dan sentimennya."
    )

    review = st.text_area(
        "Tuliskan ulasan kampus:",
        placeholder=(
            "Contoh: Fasilitas kampus cukup nyaman, "
            "tetapi area parkir masih kurang."
        ),
        height=150,
        key="input_ulasan",
        disabled=False
    )

    if st.button(
        "🔍 Analisis Sekarang",
        type="primary",
        key="tombol_analisis"
    ):

        if not review.strip():

            st.warning(
                "Silakan masukkan ulasan terlebih dahulu."
            )

            st.session_state.hasil_analisis = None

        else:

            try:

                with st.spinner(
                    "Model IndoBERT sedang menganalisis ulasan..."
                ):

                    tokenizer, model, device = load_model()

                    result = predict_review(
                        review,
                        tokenizer,
                        model,
                        device
                    )

                st.session_state.hasil_analisis = {
                    "review": review,
                    "result": result
                }

            except Exception as e:

                st.session_state.hasil_analisis = None

                st.error(
                    f"Terjadi kesalahan saat analisis: {e}"
                )

    if st.session_state.get("hasil_analisis") is not None:

        hasil = st.session_state.hasil_analisis
        result = hasil["result"]

        st.success(
            "Analisis berhasil diselesaikan!"
        )

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.subheader("🔎 Aspek")

                st.write(result["aspek"])

                st.progress(
                    result["confidence_aspek"]
                )

                st.caption(
                    f"Confidence: "
                    f"{result['confidence_aspek']:.2%}"
                )

        with col2:

            with st.container(border=True):

                st.subheader("💬 Sentimen")

                st.write(result["sentimen"])

                st.progress(
                    result["confidence_sentimen"]
                )

                st.caption(
                    f"Confidence: "
                    f"{result['confidence_sentimen']:.2%}"
                )

        st.divider()

        st.subheader("Ulasan yang Dianalisis")

        st.info(hasil["review"])

        st.caption(
            "Confidence merupakan tingkat keyakinan model "
            "berdasarkan probabilitas prediksi."
        )


# =====================================
# 10. HALAMAN RIWAYAT ULASAN
# =====================================

elif menu == "Riwayat Ulasan":

    st.title("Riwayat Ulasan Kampus")

    st.caption(
        "Kumpulan ulasan yang terdapat dalam dataset penelitian."
    )

    if df.empty:

        st.warning(
            "Dataset tidak ditemukan atau tidak memiliki data."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            selected_aspect = st.selectbox(
                "Filter Aspek",
                ["Semua Aspek"] + ASPECT_NAMES
            )

        with col2:

            selected_sentiment = st.selectbox(
                "Filter Sentimen",
                ["Semua Sentimen"] + SENTIMENT_NAMES
            )

        filtered_df = df.copy()

        if selected_aspect != "Semua Aspek":

            filtered_df = filtered_df[
                filtered_df["Aspek"] == selected_aspect
            ]

        if selected_sentiment != "Semua Sentimen":

            filtered_df = filtered_df[
                filtered_df["Sentimen"] == selected_sentiment
            ]

        st.write(
            f"Menampilkan **{len(filtered_df)}** data ulasan."
        )

        st.divider()

        for i, row in filtered_df.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"**Ulasan {i + 1}**"
                )

                st.write(row["Ulasan"])

                col_aspek, col_sentimen = st.columns(2)

                with col_aspek:

                    st.markdown("**Aspek**")
                    st.write(row["Aspek"])

                with col_sentimen:

                    st.markdown("**Sentimen**")
                    st.write(row["Sentimen"])


# =====================================
# 11. HALAMAN STATISTIK EVALUASI
# =====================================

elif menu == "Statistik Evaluasi":

    st.title("Statistik Evaluasi Kampus")

    st.caption(
        "Ringkasan distribusi data berdasarkan aspek dan sentimen."
    )

    if df.empty:

        st.warning(
            "Dataset tidak ditemukan atau tidak memiliki data."
        )

    else:

        total = len(df)

        positif = int(
            (df["Sentimen"] == "Positif").sum()
        )

        negatif = int(
            (df["Sentimen"] == "Negatif").sum()
        )

        netral = int(
            (df["Sentimen"] == "Netral").sum()
        )

        # RINGKASAN DATA

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Data", total)

        with col2:
            st.metric("Positif", positif)

        with col3:
            st.metric("Negatif", negatif)

        with col4:
            st.metric("Netral", netral)

        st.divider()

        # DISTRIBUSI ASPEK

        st.subheader("📊 Distribusi Aspek")

        aspect_counts = (
            df["Aspek"]
            .value_counts()
            .reindex(ASPECT_NAMES, fill_value=0)
        )

        st.bar_chart(
            aspect_counts,
            horizontal=True
        )

        # DISTRIBUSI SENTIMEN

        st.subheader("📈 Distribusi Sentimen")

        sentiment_counts = (
            df["Sentimen"]
            .value_counts()
            .reindex(SENTIMENT_NAMES, fill_value=0)
        )

        st.bar_chart(sentiment_counts)

        st.divider()

        st.subheader("Keterangan")

        st.info(
            "Statistik ini dihitung berdasarkan label anotasi "
            "pada dataset penelitian, bukan berdasarkan hasil "
            "prediksi model IndoBERT."
        )

        # INSIGHT EVALUASI KAMPUS

        st.divider()

        st.subheader("💡 Insight Evaluasi Kampus")

        top_aspect = aspect_counts.idxmax()
        top_aspect_total = int(aspect_counts.max())

        dominant_sentiment = sentiment_counts.idxmax()
        dominant_total = int(sentiment_counts.max())

        positive_percentage = (positif / total) * 100
        negative_percentage = (negatif / total) * 100
        neutral_percentage = (netral / total) * 100

        # KARTU INSIGHT

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown(
                    "<p style='color:#18392D !important; "
                    "font-weight:bold;'>Aspek Paling Banyak Dibahas</p>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<h3 style='color:#006B45 !important;'>{top_aspect}</h3>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<p style='color:#52665A !important;'>"
                    f"{top_aspect_total} ulasan</p>",
                    unsafe_allow_html=True
                )

        with col2:

            with st.container(border=True):

                st.markdown(
                    "<p style='color:#18392D !important; "
                    "font-weight:bold;'>Sentimen Paling Dominan</p>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<h3 style='color:#006B45 !important;'>"
                    f"{dominant_sentiment}</h3>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<p style='color:#52665A !important;'>"
                    f"{dominant_total} ulasan</p>",
                    unsafe_allow_html=True
                )

        # PERSENTASE SENTIMEN

        st.markdown(
            "<h3 style='color:#006B45 !important;'>"
            "Persentase Sentimen</h3>",
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Positif",
                f"{positive_percentage:.1f}%"
            )

        with col2:

            st.metric(
                "Negatif",
                f"{negative_percentage:.1f}%"
            )

        with col3:

            st.metric(
                "Netral",
                f"{neutral_percentage:.1f}%"
            )


# =====================================
# 12. FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        Campus Quality Evaluation & Aspect-Based Sentiment Agent
        <br>
        UIN Sunan Gunung Djati Bandung
    </div>
    """,
    unsafe_allow_html=True
)
