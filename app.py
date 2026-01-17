import streamlit as st
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Online Course Recommender (Hybrid)", layout="wide")

# =========================
# Sidebar
# =========================
st.sidebar.title("⚙️ Settings")

uploaded = st.sidebar.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
DEFAULT_PATH = "/content/online_course_recommendation_v2 (1).xlsx"

default_top_k = st.sidebar.number_input("Top-K recommendations", min_value=1, max_value=50, value=5, step=1)
alpha = st.sidebar.slider("Hybrid α (content weight)", min_value=0.0, max_value=1.0, value=0.40, step=0.05)
unique_instructor = st.sidebar.checkbox("Ensure unique instructor", value=True)

st.title("🎓 Online Course Recommendation System — Hybrid (Content + MF)")
st.markdown(
    "This app blends **content similarity** with **collaborative (item-item) similarity** "
    "from BM25-weighted item-user interactions reduced via **SVD**. "
    "Tune α to bias towards content (α→1) or collaborative signals (α→0)."
)

# =========================
# Helpers
# =========================
def _safe_numeric(df, cols):
    use = [c for c in cols if c in df.columns]
    if not use:
        return csr_matrix((df.shape[0], 0)), [], None
    df[use] = df[use].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    scaler = MinMaxScaler()
    arr = scaler.fit_transform(df[use])
    return csr_matrix(arr), use, scaler

def _safe_onehot(df, cols):
    ohe_cols = [c for c in cols if c in df.columns]
    if not ohe_cols:
        return csr_matrix((df.shape[0], 0)), [], None
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    trans = ohe.fit_transform(df[ohe_cols].astype(str))
    cat_sparse = csr_matrix(trans) if isinstance(trans, np.ndarray) else trans.tocsr()
    return cat_sparse, ohe_cols, ohe

def bm25_weight(X, K1=1.2, B=0.75):
    X = X.tocsr().astype(np.float32)
    row_sums = np.array(X.sum(axis=1)).ravel()
    avgdl = row_sums.mean() if row_sums.size else 1.0
    rows, cols = X.nonzero()
    data = []
    for r, c in zip(rows, cols):
        tf = X[r, c]
        denom = tf + K1 * (1 - B + B * (row_sums[r] / (avgdl + 1e-9)))
        score = (tf * (K1 + 1)) / (denom + 1e-9)
        data.append(score)
    return csr_matrix((data, (rows, cols)), shape=X.shape)

# =========================
# Cached loaders
# =========================
@st.cache_data(show_spinner=True)
def load_data(file):
    if str(file).endswith(".xlsx"):
        return pd.read_excel(file)
    return pd.read_csv(file)

# =========================
# Build models
# =========================
@st.cache_resource(show_spinner=True)
def build_models(df, tfidf_max_features=12000, tfidf_ngram=(1, 3), n_factors=150):
    for c in ["course_name", "course_description", "tags", "category", "instructor", "difficulty_level"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["combined_text"] = (
        df["course_name"] + " " + df["difficulty_level"] + " " +
        df["category"] + " " + df["tags"] + " " +
        df["instructor"] + " " + df["course_description"]
    ).str.lower()

    tfidf = TfidfVectorizer(stop_words="english", max_features=tfidf_max_features, ngram_range=tfidf_ngram, min_df=2)
    content_feat = tfidf.fit_transform(df["combined_text"])

    num_sparse, num_cols, scaler = _safe_numeric(df, ["course_price", "course_duration_hours", "rating", "enrollment_numbers", "time_spent_hours"])
    cat_sparse, cat_cols, ohe = _safe_onehot(df, ["difficulty_level", "certification_offered", "study_material_available", "instructor"])

    X_content = hstack([content_feat, cat_sparse, num_sparse], format="csr")
    content_nn = NearestNeighbors(n_neighbors=200, metric="cosine", algorithm="brute", n_jobs=-1)
    content_nn.fit(X_content)

    if "rating" in df.columns and "time_spent_hours" in df.columns:
        df["interaction_strength"] = df["rating"].fillna(0.0) * np.log1p(df["time_spent_hours"].fillna(0.0))
        df.loc[df["interaction_strength"] == 0, "interaction_strength"] = df["rating"].fillna(0.0)
    elif "rating" in df.columns:
        df["interaction_strength"] = df["rating"].fillna(0.0)
    elif "time_spent_hours" in df.columns:
        df["interaction_strength"] = df["time_spent_hours"].fillna(0.0)
    else:
        df["interaction_strength"] = 1.0

    for c in ["user_id", "course_id"]:
        if c not in df.columns:
            df[c] = np.arange(len(df))

    interactions = df[["user_id", "course_id", "interaction_strength"]].copy()
    interactions["user_id"] = interactions["user_id"].astype("category")
    interactions["course_id"] = interactions["course_id"].astype("category")

    user_ids = interactions["user_id"].cat.categories
    item_ids = interactions["course_id"].cat.categories

    user_index = pd.Series(range(len(user_ids)), index=user_ids)
    item_index = pd.Series(range(len(item_ids)), index=item_ids)

    rows = interactions["course_id"].map(item_index).values
    cols = interactions["user_id"].map(user_index).values
    vals = interactions["interaction_strength"].values.astype(np.float32)
    item_user_mat = csr_matrix((vals, (rows, cols)), shape=(len(item_ids), len(user_ids)))

    item_user_bm25 = bm25_weight(item_user_mat)
    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    item_factors = svd.fit_transform(item_user_bm25)
    item_factors_norm = item_factors / (np.linalg.norm(item_factors, axis=1, keepdims=True) + 1e-9)
    item_nn = NearestNeighbors(n_neighbors=200, metric="cosine", algorithm="brute", n_jobs=-1)
    item_nn.fit(item_factors_norm)

    cid2dfidx = pd.Series(df.index.values, index=df["course_id"]).to_dict()
    cid2row = {int(cid): int(i) for i, cid in enumerate(item_ids)}
    row2cid = {int(i): int(cid) for i, cid in enumerate(item_ids)}

    return dict(
        df=df, tfidf=tfidf, scaler=scaler, ohe=ohe, num_cols=num_cols, cat_cols=cat_cols,
        X_content=X_content, content_nn=content_nn, item_factors_norm=item_factors_norm,
        item_nn=item_nn, user_ids=list(user_ids), item_ids=list(item_ids),
        cid2dfidx=cid2dfidx, cid2row=cid2row, row2cid=row2cid
    )

# =========================
# Hybrid recommendation
# =========================
def recommend_hybrid_fixed(bundle, course_id, top_n=5, alpha=0.4, ensure_unique_instructor=False):
    df = bundle["df"]
    X_content = bundle["X_content"]
    cid2dfidx = bundle["cid2dfidx"]

    if course_id not in cid2dfidx:
        return pd.DataFrame([])

    idx = cid2dfidx[course_id]
    content_nn = bundle["content_nn"]
    item_nn = bundle["item_nn"]
    item_factors_norm = bundle["item_factors_norm"]
    cid2row = bundle["cid2row"]
    row2cid = bundle["row2cid"]

    # Content-based
    dists, neighs = content_nn.kneighbors(X_content[idx], n_neighbors=top_n*10)
    content_scores = {int(df.loc[n, "course_id"]): 1 - float(dist) for n, dist in zip(neighs.flatten(), dists.flatten()) if int(df.loc[n, "course_id"]) != course_id}

    # Collaborative-based
    if course_id in cid2row:
        row = cid2row[course_id]
        dists_mf, neighs_mf = item_nn.kneighbors(item_factors_norm[row].reshape(1, -1), n_neighbors=top_n*10)
        collab_scores = {int(row2cid[r]): 1 - float(dist) for r, dist in zip(neighs_mf.flatten(), dists_mf.flatten()) if int(row2cid[r]) != course_id}
    else:
        collab_scores = {}

    # Merge hybrid
    hybrid_rows = []
    for cid in set(list(content_scores.keys()) + list(collab_scores.keys())):
        c_score = content_scores.get(cid, 0.0)
        m_score = collab_scores.get(cid, 0.0)
        hybrid_score = alpha * c_score + (1 - alpha) * m_score
        rr = df.loc[cid2dfidx[cid]]
        hybrid_rows.append({
            "course_id": cid,
            "course_name": rr.get("course_name", ""),
            "instructor": rr.get("instructor", None),
            "difficulty": rr.get("difficulty_level", None),
            "rating": rr.get("rating", None),
            "content_score": round(c_score, 4),
            "collab_score": round(m_score, 4),
            "hybrid_score": round(hybrid_score, 4)
        })

    out = pd.DataFrame(hybrid_rows).sort_values("hybrid_score", ascending=False)
    if ensure_unique_instructor:
        seen = set(); keep_idx = []
        for i, r in out.iterrows():
            instr = r.get("instructor")
            if instr in seen:
                continue
            seen.add(instr)
            keep_idx.append(i)
            if len(keep_idx) >= top_n:
                break
        return out.loc[keep_idx].reset_index(drop=True)
    return out.head(top_n).reset_index(drop=True)

# =========================
# Load dataset
# =========================
try:
    if uploaded is not None:
        df = load_data(uploaded)
        st.sidebar.success("✅ Using uploaded file")
    else:
        df = load_data(DEFAULT_PATH)
        st.sidebar.info(f"ℹ️ Using default file:\n{DEFAULT_PATH}")
except Exception as e:
    st.error(f"❌ Could not load a dataset.\n\n{e}")
    st.stop()

with st.spinner("Building models..."):
    bundle = build_models(df)

# =========================
# Query course
# =========================
left, right = st.columns([2, 1])
with left:
    if "course_name" in df.columns and "course_id" in df.columns:
        names = df[["course_id", "course_name"]].drop_duplicates()
        names["label"] = names["course_name"].astype(str) + "  •  (id=" + names["course_id"].astype(str) + ")"
        selected_label = st.selectbox("Pick a query course", names["label"].tolist())
        course_id = int(selected_label.split("id=")[-1].rstrip(")"))
        st.caption(f"Selected course_id: **{course_id}**")
    elif "course_id" in df.columns:
        course_id = int(st.number_input("Enter course_id", min_value=0, value=int(df["course_id"].iloc[0])))
    else:
        st.error("No `course_id` column found; cannot run recommendations.")
        st.stop()

with right:
    st.metric("Rows", f"{len(df):,}")
    st.metric("Unique courses", f"{df['course_id'].nunique() if 'course_id' in df.columns else len(df):,}")

# =========================
# Run recommendations
# =========================
if st.button("🔎 Get Recommendations"):
    with st.spinner("Computing hybrid recommendations..."):
        recs = recommend_hybrid_fixed(bundle, course_id, top_n=default_top_k,
                                      alpha=alpha, ensure_unique_instructor=unique_instructor)
    if recs.empty:
        st.warning("No recommendations found for this query course.")
    else:
        st.subheader("⭐ Hybrid Recommendations")
        st.dataframe(recs.reset_index(drop=True))

st.caption("Tip: Tune α — higher = more content-driven; lower = more collaborative. Enable *unique instructor* to diversify recommendations.")
