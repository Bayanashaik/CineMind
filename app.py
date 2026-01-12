import streamlit as st
import pymongo
import os
from sentence_transformers import SentenceTransformer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CineMind – AI Movie Finder",
    page_icon="🍿",
    layout="wide"
)

# ---------------- GLOBAL CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

/* -------- BACKGROUND (BLACK GRADIENT ONLY) -------- */
.stApp {
    background: linear-gradient(135deg, #000000, #0b0b0b, #111111);
    font-family: 'Inter', sans-serif;
    color: #ffd1e6;
}

/* -------- HEADING (SAME GLOW AS SLIDER) -------- */
.main-title {
    text-align: center;
    font-size: 3.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ff005c, #b0004b, #3a0018);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow:
    0 0 10px rgba(255,0,92,0.4),
    0 0 20px rgba(176,0,75,0.35),
    0 0 35px rgba(58,0,24,0.45);

}

.subtitle {
    text-align: center;
    font-size: 1.2rem;
    color: #f8c7d8;
    margin-bottom: 2.5rem;
}

/* -------- SEARCH BAR -------- */
.search-wrapper {
    position: relative;
    max-width: 760px;
    margin: auto;
    box-shadow:
        0 0 16px rgba(255,0,92,0.9),
        0 0 32px rgba(176,0,75,0.8);
}

.search-wrapper input {
    background: rgba(255,255,255,0.05) !important;
    color: #ffd1e6 !important;
    border-radius: 16px !important;
    border: none !important;
    padding: 16px 52px 16px 20px !important;
    font-size: 16px !important;
    outline: none !important;

    box-shadow:
        0 0 16px rgba(255,0,92,0.9),
        0 0 32px rgba(176,0,75,0.8);
}

.search-wrapper input:focus {
    box-shadow:
        0 0 16px rgba(255,0,92,0.9),
        0 0 32px rgba(176,0,75,0.8);
}


/* -------- SLIDER -------- */
.stSlider > label {
    color: #ffd1e6 !important;
    font-weight: 600;
}

.stSlider > div > div > div {
    background: linear-gradient(135deg, #ff005c, #b0004b, #3a0018) !important;
}

.stSlider > div > div > div > div {
    background: linear-gradient(135deg, #ff005c, #b0004b) !important;
    border: 3px solid #ffd1e6 !important;
    box-shadow:
        0 0 16px rgba(255,0,92,0.9),
        0 0 32px rgba(176,0,75,0.8);
}

/* -------- SECTION HEADER -------- */
.section-header {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ff005c, #b0004b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 3rem 0 1.8rem;
}

/* -------- MOVIE CARD -------- */
.movie-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 22px;
    min-height: 270px;
    border: 1px solid rgba(255,0,92,0.35);
    box-shadow: 0 10px 30px rgba(0,0,0,0.7);
    transition: transform 0.35s ease, box-shadow 0.35s ease;
}

.movie-card:hover {
    transform: translateY(-10px);
    box-shadow: 0 22px 55px rgba(255,0,92,0.8);
}

.movie-card h4 {
    font-size: 1.3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ff005c, #b0004b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------- MONGODB ----------------
MONGODB_URI = os.getenv("MONGODB_URI")
if not MONGODB_URI:
    st.error("❌ MONGODB_URI environment variable is not set")
    st.stop()

client = pymongo.MongoClient(MONGODB_URI)
db = client.sample_mflix
collection = db.movies

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

model = load_model()

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title"><span style="-webkit-text-fill-color: initial;">🍿</span> CineMind – AI Movie Finder</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Find movies by meaning, mood, and story ✨</div>',
    unsafe_allow_html=True
)

# ---------------- SEARCH ----------------
st.markdown('<div class="search-wrapper">', unsafe_allow_html=True)
query = st.text_input(
    "",
    placeholder="Search: emotional romantic comedy, dark crime thriller...",
    label_visibility="collapsed"
)


# ---------------- SLIDER ----------------
k = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=12,
    value=6
)

# ---------------- SEARCH LOGIC ----------------
if query:
    with st.spinner("Finding movies for you..."):
        query_vector = model.encode(query).tolist()

        results = list(collection.aggregate([
            {
                "$vectorSearch": {
                    "index": "plot_vector_index",
                    "queryVector": query_vector,
                    "path": "plot_embedding",
                    "numCandidates": 150,
                    "limit": k
                }
            }
        ]))

    if results:
        st.markdown(
    '<div class="section-header"><span style="-webkit-text-fill-color: initial;">🎯</span> Recommended Movies</div>',
    unsafe_allow_html=True
)


        cols = st.columns(3)
        for i, movie in enumerate(results):
            with cols[i % 3]:
                st.markdown(
                    f"""
                    <div class="movie-card">
                        <h4>{movie.get('title','Unknown')}</h4>
                        <p style="font-size:14px; color:#ffb3cc;">
                            ⭐ IMDb: <strong>{movie.get('imdb',{}).get('rating','N/A')}</strong>
                        </p>
                        <p style="font-size:13px; color:#ffd1e6; line-height:1.6;">
                            {movie.get('plot','No plot available')[:140]}...
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.warning("No movies found. Try another description.")
