import ast
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "CineScope_cleaned.csv"
EVAL_PATH = ROOT / "CineScope_model_evaluation.csv"
LOG_PATH = ROOT / "CineScope_cleaning_log.csv"
MODEL_PATH = ROOT / "CineScope_revenue_model.joblib"

st.set_page_config(page_title="CineScope | Movie Intelligence", page_icon="🎬", layout="wide")

# Visual theme
st.markdown("""
<style>
  .stApp { background: #0b1020; color: #eef2ff; }
  [data-testid="stSidebar"] { background: #11182b; }
  .hero { padding: 1.5rem 1.8rem; border: 1px solid #263452; border-radius: 18px;
          background: linear-gradient(120deg,#182744,#11182b 65%,#261a3b); margin-bottom: 1rem; }
  .hero h1 { margin: 0; font-size: 2.5rem; letter-spacing: -.04em; }
  .hero p { color: #aab8d4; margin: .4rem 0 0; }
  div[data-testid="stMetric"] { background:#141e33; border:1px solid #263452; padding:15px; border-radius:14px; }
  h2, h3 { letter-spacing: -.02em; }
</style>
<div class="hero"><h1>🎬 CineScope</h1><p>Movie intelligence • Explore performance, discover patterns, estimate revenue</p></div>
""", unsafe_allow_html=True)

@st.cache_data

def load_data():
    df = pd.read_csv(DATA_PATH)
    for col in ["release_year", "release_month", "budget", "revenue", "runtime", "vote_average", "vote_count", "popularity", "profit", "roi_percent"]:
        if col in df: df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

@st.cache_data

def load_eval():
    return pd.read_csv(EVAL_PATH)

@st.cache_data

def load_log():
    return pd.read_csv(LOG_PATH)

@st.cache_resource

def load_model():
    return joblib.load(MODEL_PATH)

def money(value):
    if pd.isna(value): return "N/A"
    return f"${value:,.0f}"

def list_values(v):
    if isinstance(v, list): return v
    if pd.isna(v): return []
    try:
        x = ast.literal_eval(str(v))
        return x if isinstance(x, list) else []
    except Exception: return []

df = load_data()
evaluation = load_eval()
cleaning_log = load_log()

# Sidebar filters
st.sidebar.title("Explore the dataset")
years = sorted(df["release_year"].dropna().astype(int).unique())
if years:
    year_range = st.sidebar.slider("Release year", int(min(years)), int(max(years)), (int(min(years)), int(max(years))))
else: year_range = (0, 9999)
genres = sorted(df["primary_genre"].dropna().astype(str).unique())
selected_genres = st.sidebar.multiselect("Primary genre", genres, default=[])
min_rating = st.sidebar.slider("Minimum vote average", 0.0, 10.0, 0.0, 0.5)
search = st.sidebar.text_input("Search title", placeholder="e.g. Avatar")

filtered = df.copy()
if "release_year" in filtered:
    filtered = filtered[filtered["release_year"].between(year_range[0], year_range[1])]
if selected_genres:
    filtered = filtered[filtered["primary_genre"].isin(selected_genres)]
filtered = filtered[filtered["vote_average"].fillna(0) >= min_rating]
if search.strip():
    filtered = filtered[filtered["title"].fillna("").str.contains(search.strip(), case=False, regex=False)]

# KPI strip
k1,k2,k3,k4 = st.columns(4)
k1.metric("Movies in view", f"{len(filtered):,}")
k2.metric("Median rating", f"{filtered['vote_average'].median():.1f}/10" if filtered["vote_average"].notna().any() else "N/A")
k3.metric("Total recorded revenue", money(filtered["revenue"].sum(min_count=1)))
k4.metric("Median runtime", f"{filtered['runtime'].median():.0f} min" if filtered["runtime"].notna().any() else "N/A")

analytics_tab, discover_tab, predict_tab, model_tab, data_tab = st.tabs(["📊 Analytics", "🔎 Movie explorer", "💰 Revenue predictor", "🧪 Model evaluation", "🧹 Data & cleaning"])

with analytics_tab:
    st.subheader("Patterns across the movie catalogue")
    a,b = st.columns(2)
    with a:
        genre_counts = filtered["primary_genre"].fillna("Unknown").value_counts().head(12).rename_axis("Genre").reset_index(name="Movies")
        st.plotly_chart(px.bar(genre_counts, x="Movies", y="Genre", orientation="h", title="Movies by primary genre", template="plotly_dark", color="Movies"), use_container_width=True)
    with b:
        yearly = filtered.dropna(subset=["release_year"]).groupby("release_year", as_index=False).agg(Movies=("id","count"), Median_Rating=("vote_average","median"))
        st.plotly_chart(px.line(yearly, x="release_year", y="Movies", markers=True, title="Movies released by year", template="plotly_dark"), use_container_width=True)
    c,d = st.columns(2)
    with c:
        scatter = filtered.dropna(subset=["budget","revenue"])
        if not scatter.empty:
            st.plotly_chart(px.scatter(scatter, x="budget", y="revenue", hover_name="title", color="primary_genre", size="vote_count", size_max=18, title="Budget vs revenue", template="plotly_dark", labels={"budget":"Budget (USD)","revenue":"Revenue (USD)"}), use_container_width=True)
        else: st.info("No records with both budget and revenue in this filter selection.")
    with d:
        rating = filtered.dropna(subset=["vote_average"])
        st.plotly_chart(px.histogram(rating, x="vote_average", nbins=20, title="Rating distribution", template="plotly_dark"), use_container_width=True)

with discover_tab:
    st.subheader("Movie explorer")
    sort_options = ["popularity", "vote_average", "revenue", "release_year", "vote_count"]
    sort_by = st.selectbox("Sort results by", sort_options, index=0)
    sort_df = filtered.sort_values(sort_by, ascending=False, na_position="last")
    show_cols = [c for c in ["title","release_year","primary_genre","vote_average","vote_count","budget","revenue","runtime","overview"] if c in sort_df]
    st.dataframe(sort_df[show_cols], use_container_width=True, hide_index=True, column_config={"budget":st.column_config.NumberColumn(format="$%.0f"),"revenue":st.column_config.NumberColumn(format="$%.0f"),"vote_average":st.column_config.NumberColumn(format="%.1f"),"overview":st.column_config.TextColumn(width="large")})
    titles = sort_df["title"].dropna().astype(str).unique().tolist()
    if titles:
        chosen = st.selectbox("Open a movie", titles)
        row = sort_df[sort_df["title"].astype(str)==chosen].iloc[0]
        st.markdown(f"### {row.get('title','Movie')} ({int(row['release_year']) if pd.notna(row.get('release_year')) else 'Year unknown'})")
        st.write(row.get("overview") or "No overview available.")
        x1,x2,x3,x4 = st.columns(4)
        x1.metric("Rating", f"{row['vote_average']:.1f}/10" if pd.notna(row.get('vote_average')) else "N/A")
        x2.metric("Budget", money(row.get("budget")))
        x3.metric("Revenue", money(row.get("revenue")))
        x4.metric("Runtime", f"{row['runtime']:.0f} min" if pd.notna(row.get("runtime")) else "N/A")

with predict_tab:
    st.subheader("Estimate a movie's revenue")
    st.caption("This estimate uses the saved Random Forest regression pipeline. It is an exploratory estimate, not a guaranteed box-office result.")
    try:
        model = load_model()
        with st.form("revenue_form"):
            left,right = st.columns(2)
            with left:
                budget = st.number_input("Production budget (USD)", min_value=0.0, value=50_000_000.0, step=1_000_000.0)
                runtime = st.number_input("Runtime (minutes)", min_value=1.0, max_value=500.0, value=110.0, step=1.0)
                release_year = st.number_input("Release year", min_value=1900, max_value=2100, value=2026, step=1)
                release_month = st.selectbox("Release month", list(range(1,13)), index=6)
            with right:
                genre_options = sorted(df["primary_genre"].dropna().astype(str).unique())
                primary_genre = st.selectbox("Primary genre", genre_options, index=genre_options.index("Drama") if "Drama" in genre_options else 0)
                language_options = sorted(df["original_language"].dropna().astype(str).unique())
                original_language = st.selectbox("Original language", language_options, index=language_options.index("en") if "en" in language_options else 0)
                genre_count = st.number_input("Number of genres", min_value=1, max_value=20, value=2, step=1)
                company_count = st.number_input("Production companies", min_value=0, max_value=50, value=2, step=1)
                country_count = st.number_input("Production countries", min_value=1, max_value=30, value=1, step=1)
            submitted = st.form_submit_button("Estimate revenue", type="primary", use_container_width=True)
        if submitted:
            features = pd.DataFrame([{"budget":budget,"runtime":runtime,"release_year":release_year,"release_month":release_month,"genre_count":genre_count,"company_count":company_count,"country_count":country_count,"primary_genre":primary_genre,"original_language":original_language}])
            prediction = float(np.asarray(model.predict(features)).reshape(-1)[0])
            prediction = max(0.0, prediction) if np.isfinite(prediction) else prediction
            st.success(f"Estimated revenue: {money(prediction)}")
            st.caption("The model was trained on historical data. Predictions for future release years may be less reliable.")
    except Exception as e:
        st.error("The saved model could not be loaded in this environment. Use the pinned requirements in the project folder, then restart the app.")
        st.code(str(e))

with model_tab:
    st.subheader("Model performance")
    st.caption("Metrics are taken directly from the supplied model evaluation file. Lower MAE/RMSE is better; higher R² is better.")
    st.dataframe(evaluation, use_container_width=True, hide_index=True)
    e1,e2 = st.columns(2)
    with e1:
        st.plotly_chart(px.bar(evaluation, x="Model", y="MAE", title="Mean absolute error (USD)", template="plotly_dark", color="Model"), use_container_width=True)
    with e2:
        st.plotly_chart(px.bar(evaluation, x="Model", y="R2", title="R² score", template="plotly_dark", color="Model"), use_container_width=True)
    best = evaluation.loc[evaluation["R2"].idxmax()]
    st.info(f"Best R² in the supplied evaluation: {best['Model']} (R² = {best['R2']:.3f}). This is not a classification accuracy score.")

with data_tab:
    st.subheader("Cleaning log")
    st.dataframe(cleaning_log, use_container_width=True, hide_index=True)
    st.subheader("Dataset preview")
    st.caption(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data as CSV", data=csv, file_name="cinescope_filtered_movies.csv", mime="text/csv")

st.markdown("---")
st.caption("CineScope • Educational portfolio project • Revenue estimates depend on the model's training data and feature quality.")
