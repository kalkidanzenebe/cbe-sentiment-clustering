import os
import re
import html
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CBE Multilingual Sentiment Clustering",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0f294a 0%, #1e4e8c 100%);
        padding: 1.3rem 1.7rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.1rem;
        border-bottom: 4px solid #f59e0b;
    }
    .main-header h1 { margin: 0; font-size: 1.55rem; font-weight: 700; }
    .main-header p { margin: 0.3rem 0 0 0; font-size: 0.92rem; color: #dbeafe; }
    .team-strip {
        margin-top: 0.65rem;
        padding-top: 0.55rem;
        border-top: 1px solid rgba(255, 255, 255, 0.22);
        font-size: 0.86rem;
        color: #fef3c7;
        font-weight: 600;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-top: 3px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        text-align: center;
    }
    .metric-val { font-size: 1.4rem; font-weight: 700; color: #0f294a; }
    .metric-lbl { font-size: 0.78rem; color: #475569; }
    .score-box {
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = ["Negative", "Neutral", "Positive"]
COLORS = {"Negative": "#dc2626", "Neutral": "#64748b", "Positive": "#16a34a"}

# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------
@st.cache_data
def load_datasets():
    clustered_path = "clustered_cbe_comments.csv"
    val_path = "validation_sample_300.csv"

    df_clust = pd.read_csv(clustered_path, encoding="utf-8-sig") if os.path.exists(clustered_path) else pd.DataFrame()
    df_val = pd.read_csv(val_path, encoding="utf-8-sig") if os.path.exists(val_path) else pd.DataFrame()
    return df_clust, df_val


df_clust, df_val = load_datasets()

# Keep only validation rows that have both a human label and a prediction
if not df_val.empty and {"true_sentiment", "predicted_sentiment"} <= set(df_val.columns):
    df_val = df_val.dropna(subset=["true_sentiment", "predicted_sentiment"]).reset_index(drop=True)

# Headline numbers are computed from the files, so they stay correct if the data is regenerated
n_comments = len(df_clust) if not df_clust.empty else 7332
if not df_val.empty:
    val_acc = accuracy_score(df_val["true_sentiment"], df_val["predicted_sentiment"])
    val_macro_f1 = f1_score(df_val["true_sentiment"], df_val["predicted_sentiment"], labels=LABELS, average="macro", zero_division=0)
    val_pos_f1 = f1_score(df_val["true_sentiment"], df_val["predicted_sentiment"], labels=["Positive"], average=None, zero_division=0)[0]
else:
    val_acc, val_macro_f1, val_pos_f1 = 0.7367, 0.74, 0.84

# -----------------------------------------------------------------------------
# LIVE SCRIPT-AWARE HYBRID INFERENCE HELPER
# -----------------------------------------------------------------------------
AMH_MODEL = "rasyosef/bert-medium-amharic-finetuned-sentiment"
XLMR_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"


def clean_comment(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def query_hf_api(model_id: str, text: str, hf_token: str):
    if not hf_token:
        return None
    try:
        headers = {"Authorization": f"Bearer {hf_token}"}
        url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
        resp = requests.post(url, headers=headers, json={"inputs": text}, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and len(data) > 0:
                scores = data[0] if isinstance(data[0], list) else data
                return {item["label"].lower(): float(item["score"]) for item in scores}
    except Exception:
        return None
    return None


def fallback_lexicon_scores(text: str):
    t = text.lower()
    pos_terms = [
        "good", "great", "amazing", "best", "love", "thanks", "thank", "proud", "brilliant",
        "excellent", "wow", "nice", "congrats", "gobez", "ameseginalew", "enameseginalen",
        "mashallah", "masha allah", "alhamdulillah", "yseral", "በጣም ጥሩ", "ጎበዝ", "እናመሰግናለን",
        "ተባረክ", "ድንቅ", "ማሻ አላህ", "አልሀምዱሊለህ", "ይሰራል", "ደስ", "ምርጥ", "❤", "👍", "🎉", "🔥", "😊"
    ]
    neg_terms = [
        "bad", "worst", "scam", "steal", "robbery", "error", "problem", "glitch", "hack",
        "not working", "stupid", "nonsense", "broken", "failed", "delay", "ayseram", "leba",
        "ሌባ", "አይሰራም", "ችግር", "ዘረፋ", "ዝርፊያ", "ውሸት", "አልሰራልኝም", "ተበላሸ", "ብሬን በላኝ",
        "መሀይም", "ብሮክራሲ", "😡", "😭", "👎"
    ]
    pos_hits = sum(1 for w in pos_terms if w in t)
    neg_hits = sum(1 for w in neg_terms if w in t)
    is_question = "?" in t or any(q in t for q in ["how", "what", "why", "when", "እንዴት", "መቼ", "ምን", "ወይ", "indet", "endate"])

    if pos_hits > neg_hits:
        return np.array([0.05, 0.12, 0.83])
    elif neg_hits > pos_hits:
        return np.array([0.81, 0.14, 0.05])
    elif is_question:
        return np.array([0.12, 0.78, 0.10])
    return np.array([0.14, 0.70, 0.16])


def predict_hybrid_sentiment(raw_text: str, hf_token: str = ""):
    cleaned = clean_comment(raw_text)
    has_ethiopic = bool(re.search(r"[\u1200-\u137F]", cleaned))
    has_latin = bool(re.search(r"[A-Za-z]", cleaned))

    if has_ethiopic and not has_latin:
        script_type = "Amharic (Ge'ez)"
        w_amh = 0.70
    elif has_ethiopic and has_latin:
        script_type = "Code-switched (Amharic + Latin)"
        w_amh = 0.50
    else:
        script_type = "English / Romanized Amharic / Emoji"
        w_amh = 0.00

    xlmr_res = query_hf_api(XLMR_MODEL, cleaned, hf_token)
    amh_res = query_hf_api(AMH_MODEL, cleaned, hf_token) if has_ethiopic else None

    live = bool(xlmr_res)
    if live:
        p_xlmr = np.array([
            xlmr_res.get("negative", xlmr_res.get("label_0", 0.0)),
            xlmr_res.get("neutral", xlmr_res.get("label_1", 0.0)),
            xlmr_res.get("positive", xlmr_res.get("label_2", 0.0)),
        ])
        p_xlmr = p_xlmr / np.sum(p_xlmr)
    else:
        p_xlmr = fallback_lexicon_scores(cleaned)

    if has_ethiopic and amh_res:
        p_neg_amh = amh_res.get("negative", amh_res.get("label_0", 0.5))
        p_pos_amh = amh_res.get("positive", amh_res.get("label_1", 0.5))
        conf = abs(p_pos_amh - p_neg_amh)
        p_neu_amh = 1.0 - conf
        p_3d_amh = np.array([p_neg_amh * conf, p_neu_amh, p_pos_amh * conf])
        p_hybrid = w_amh * p_3d_amh + (1.0 - w_amh) * p_xlmr
    else:
        p_hybrid = p_xlmr

    p_hybrid = p_hybrid / np.sum(p_hybrid)
    pred_label = LABELS[int(np.argmax(p_hybrid))]

    return {
        "script_type": script_type,
        "w_amh": w_amh,
        "probs": {"Negative": float(p_hybrid[0]), "Neutral": float(p_hybrid[1]), "Positive": float(p_hybrid[2])},
        "predicted_sentiment": pred_label,
        "live": live,
    }


# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏛️ Addis Ababa University")
    st.caption("College of Technology and Built Environment")
    st.markdown("---")
    st.markdown("**Project:** Unsupervised sentiment clustering of CBE comments")
    st.markdown("---")
    hf_token_input = st.text_input(
        "Hugging Face API Token (optional)",
        type="password",
        help="Enter a free Hugging Face token to run the transformer models in Tab 1. Without it, a simple keyword scorer is used.",
    )

# -----------------------------------------------------------------------------
# HEADER & KPI STRIP
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🏦 Unsupervised Sentiment Clustering of Multilingual CBE YouTube Comments</h1>
        <p>Addis Ababa University • Amharic-BERT + XLM-RoBERTa features • Human validation</p>
        <div class="team-strip">
            Group Members: &nbsp; 1. Kalkidan Zenebe (GSR/3488/19) &nbsp;|&nbsp; 2. Fitsum Asegahegn (GSR/4688/19) &nbsp;|&nbsp; 3. Feven Gurju (GSR/8812/19)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{n_comments:,}</div><div class="metric-lbl">Cleaned Comments</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="metric-card"><div class="metric-val">0.5810</div><div class="metric-lbl">K-Means Silhouette (vs 0.0781 baseline)</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{val_acc:.2%}</div><div class="metric-lbl">Validation Accuracy (n={len(df_val) or 300})</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{val_macro_f1:.2f} / {val_pos_f1:.2f}</div><div class="metric-lbl">Macro F1 / Positive F1</div></div>', unsafe_allow_html=True)

st.write("")

# -----------------------------------------------------------------------------
# NAVIGATION TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Live Sentiment Demo",
    "📊 2. Corpus & Cluster Explorer",
    "⚖️ 3. Feature Pivot & Algorithm Benchmark",
    "✅ 4. Human Validation",
])

# =============================================================================
# TAB 1: LIVE INTERACTIVE SENTIMENT DEMO
# =============================================================================
with tab1:
    st.subheader("Test a CBE Comment")
    st.write("Enter a comment in Amharic (Ge'ez), English, Romanized Amharic, or mixed text to get Positive, Neutral and Negative probabilities.")

    presets = {
        "Custom Input...": "",
        "Positive (Amharic + Emoji)": "የንግድ ባንክ ሞባይል ባንኪንግ በጣም ምርጥ ነው እናመሰግናለን 👍",
        "Positive (English Praise)": "The unsung pillar of the nation, Commercial Bank of Ethiopia! Amazing mobile app.",
        "Neutral (Customer Support Question)": "ከሃገር ዉጭ ያለነው ፈይዳ መታወቂያ የለንም ምን ማደረግ አለበን?",
        "Neutral (Romanized Amharic Inquiry)": "Block kale endate neu memelese michaleu?",
        "Negative (Code-Switched Criticism)": "የዛሬው እንግዳ ደግሞ ከየት የመጣ ነው? What he says is nonesense",
        "Negative (Banking Glitch Complaint)": "የራሳችን ብር እንኳን ወጪ አድርገን መጠቀም ያልቻልንበት ባንክ የብሮክራሲ ችግር የተንሰራፍበት",
    }

    selected_preset = st.selectbox("Choose a sample comment or type your own below:", list(presets.keys()))
    user_text = st.text_area(
        "Comment Text:",
        value=presets[selected_preset] if selected_preset != "Custom Input..." else "የንግድ ባንክ ሞባይል ባንኪንግ በጣም ምርጥ ነው እናመሰግናለን 👍",
        height=95,
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not user_text.strip():
            st.info("Please enter a comment first.")
        else:
            with st.spinner("Analyzing..."):
                res = predict_hybrid_sentiment(user_text, hf_token_input)

            pred = res["predicted_sentiment"]
            p_pos = res["probs"]["Positive"]
            p_neu = res["probs"]["Neutral"]
            p_neg = res["probs"]["Negative"]
            badge_color = {"Positive": "#16a34a", "Neutral": "#475569", "Negative": "#dc2626"}[pred]

            weights_html = (
                f"&nbsp;|&nbsp; <b>Amharic-BERT weight:</b> {res['w_amh']:.2f} &nbsp;|&nbsp; <b>XLM-R weight:</b> {1 - res['w_amh']:.2f}"
                if res["live"] else ""
            )
            st.markdown(
                f"""
                <div style="padding:1rem 1.2rem; border-radius:8px; border-left:6px solid {badge_color}; background:#f8fafc; margin-bottom:1rem;">
                    <div style="font-size:0.82rem; color:#64748b;">PREDICTED SENTIMENT</div>
                    <div style="font-size:1.75rem; font-weight:800; color:{badge_color};">{pred.upper()}</div>
                    <div style="margin-top:0.35rem; font-size:0.88rem;">
                        <b>Script:</b> {res['script_type']} {weights_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(f'<div class="score-box" style="border-top:4px solid #16a34a;"><div style="color:#16a34a; font-weight:700;">POSITIVE</div><div style="font-size:1.6rem; font-weight:800;">{p_pos*100:.1f}%</div></div>', unsafe_allow_html=True)
            with s2:
                st.markdown(f'<div class="score-box" style="border-top:4px solid #64748b;"><div style="color:#475569; font-weight:700;">NEUTRAL</div><div style="font-size:1.6rem; font-weight:800;">{p_neu*100:.1f}%</div></div>', unsafe_allow_html=True)
            with s3:
                st.markdown(f'<div class="score-box" style="border-top:4px solid #dc2626;"><div style="color:#dc2626; font-weight:700;">NEGATIVE</div><div style="font-size:1.6rem; font-weight:800;">{p_neg*100:.1f}%</div></div>', unsafe_allow_html=True)

            st.write("")
            prob_df = pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Probability": [p_pos, p_neu, p_neg],
            })
            fig_prob = px.bar(
                prob_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                text_auto=".3f",
                color_discrete_map=COLORS,
                title="Sentiment Probabilities",
            )
            fig_prob.update_layout(yaxis_range=[0, 1.08], showlegend=False, height=290)
            st.plotly_chart(fig_prob)
            st.caption("Engine: transformer ensemble (Hugging Face API)" if res["live"] else "Engine: keyword fallback (no API token)")

# =============================================================================
# TAB 2: CORPUS & CLUSTER EXPLORER
# =============================================================================
with tab2:
    st.subheader(f"Corpus & Sentiment Explorer (N = {n_comments:,})")
    if df_clust.empty:
        st.error("`clustered_cbe_comments.csv` not found in the app folder.")
    else:
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            sent_filter = st.multiselect("Filter by sentiment:", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
        with col_f2:
            top_langs = df_clust["language"].value_counts().head(8).index.tolist()
            lang_filter = st.multiselect("Filter by language (top 8):", ["All"] + top_langs, default=["All"])
        with col_f3:
            search_kw = st.text_input("Search keyword (Amharic or English):", "")

        filtered = df_clust[df_clust["predicted_sentiment"].isin(sent_filter)].copy()
        if "All" not in lang_filter and lang_filter:
            filtered = filtered[filtered["language"].isin(lang_filter)]
        if search_kw.strip():
            filtered = filtered[filtered["cleaned_text"].str.contains(search_kw.strip(), case=False, na=False, regex=False)]

        st.markdown(f"**Showing `{len(filtered):,}` of `{len(df_clust):,}` comments**")

        g1, g2 = st.columns([1, 1.35])
        with g1:
            dist = df_clust["predicted_sentiment"].value_counts().reset_index()
            dist.columns = ["Sentiment", "Count"]
            fig_pie = px.pie(
                dist, names="Sentiment", values="Count", hole=0.45,
                color="Sentiment", color_discrete_map=COLORS,
                title="Sentiment Distribution",
            )
            st.plotly_chart(fig_pie)

        with g2:
            sample_plot = filtered.sample(n=min(1500, len(filtered)), random_state=42) if len(filtered) > 0 else filtered
            fig_scat = px.scatter(
                sample_plot, x="prob_neg", y="prob_pos", color="predicted_sentiment",
                hover_data=["cleaned_text", "language"], color_discrete_map=COLORS,
                title="P(Negative) vs P(Positive)",
                labels={"prob_neg": "P(Negative)", "prob_pos": "P(Positive)"},
                opacity=0.65,
            )
            st.plotly_chart(fig_scat)

        st.markdown("#### Representative K-Medoids Exemplars")
        exemplars = [
            ("Positive", "(0.03, 0.08, 0.89)", "Mesha Allah Allahdulila"),
            ("Neutral", "(0.18, 0.58, 0.24)", "Enameseginalen"),
            ("Negative", "(0.71, 0.23, 0.07)", "የዛሬው እንግዳ ደግሞ ከየት የመጣ ነው? What he says is nonesense"),
        ]
        for col, (name, vec, text) in zip(st.columns(3), exemplars):
            col.markdown(
                f'<div style="padding:0.8rem 1rem; border-radius:8px; border-left:5px solid {COLORS[name]}; background:#f8fafc;">'
                f'<b style="color:{COLORS[name]};">{name}</b> <code>{vec}</code><br><i>&ldquo;{text}&rdquo;</i></div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Comment Records")
        display_cols = [c for c in ["comment_id", "cleaned_text", "language", "source_platform", "prob_pos", "prob_neu", "prob_neg", "predicted_sentiment"] if c in filtered.columns]
        st.dataframe(filtered[display_cols].head(250), height=340)

# =============================================================================
# TAB 3: FEATURE PIVOT & ALGORITHM BENCHMARK
# =============================================================================
with tab3:
    st.subheader("Feature Pivot & Clustering Algorithm Comparison")
    st.markdown(
        """
        1. **Baseline (`MiniLM-L12-v2` embeddings):** Silhouette of only **`0.0781`**. Clusters followed comment length (mean `4.82` vs `14.53` words), not sentiment.
        2. **Pivot (`Amharic-BERT + XLM-RoBERTa`):** a 3D sentiment vector `[P(Neg), P(Neu), P(Pos)]` raised the $k=3$ Silhouette to **`0.5810`**.
        """
    )

    c_left, c_right = st.columns(2)
    with c_left:
        k_df = pd.DataFrame({
            "k": [2, 3, 4, 5, 6],
            "Inertia": [973.76, 377.99, 253.31, 178.57, 134.94],
            "Silhouette": [0.5020, 0.5810, 0.5317, 0.5223, 0.5023],
        })
        fig_k = px.line(k_df, x="k", y="Silhouette", markers=True, title="Silhouette vs. k (peak at k = 3)")
        fig_k.add_vline(x=3, line_dash="dash", line_color="#dc2626")
        st.plotly_chart(fig_k)

    with c_right:
        algo_df = pd.DataFrame({
            "Algorithm": ["K-Means (k=3)", "K-Medoids (FasterPAM)", "Agglomerative (Ward)"],
            "Silhouette (↑)": [0.5810, 0.5789, 0.5416],
            "Davies-Bouldin (↓)": [0.5821, 0.5839, 0.6101],
            "Calinski-Harabasz (↑)": [15153.92, 14962.11, 12780.23],
        })
        st.markdown("#### Internal Validity Metrics")
        st.dataframe(algo_df)
        fig_algo = px.bar(
            algo_df, x="Algorithm", y=["Silhouette (↑)", "Davies-Bouldin (↓)"],
            barmode="group", title="Silhouette vs Davies-Bouldin",
        )
        st.plotly_chart(fig_algo)

# =============================================================================
# TAB 4: HUMAN VALIDATION
# =============================================================================
with tab4:
    st.subheader(f"Human Validation (n = {len(df_val) or 300})")
    if df_val.empty:
        st.error("`validation_sample_300.csv` not found in the app folder.")
    else:
        y_true = df_val["true_sentiment"]
        y_pred = df_val["predicted_sentiment"]
        acc = accuracy_score(y_true, y_pred)
        n_correct = int((y_true == y_pred).sum())

        v1, v2 = st.columns([1.05, 1.25])
        with v1:
            cm = confusion_matrix(y_true, y_pred, labels=LABELS)
            fig_cm = px.imshow(
                cm, text_auto=True, x=LABELS, y=LABELS, color_continuous_scale="Blues",
                labels=dict(x="Predicted Cluster", y="Human Label", color="Count"),
                title=f"Confusion Matrix (Accuracy = {acc:.2%}, {n_correct}/{len(df_val)})",
            )
            st.plotly_chart(fig_cm)

        with v2:
            rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
            rep_df = pd.DataFrame(rep).transpose().loc[LABELS + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
            rep_df["support"] = rep_df["support"].astype(int)
            st.markdown("#### Classification Report")
            st.dataframe(rep_df.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}))

        st.markdown("#### Misclassified Comments")
        err_df = df_val[df_val["true_sentiment"] != df_val["predicted_sentiment"]].copy()
        pair_options = ["All"] + sorted((err_df["true_sentiment"] + " → " + err_df["predicted_sentiment"]).unique().tolist())
        sel_pair = st.selectbox("Error type (human label → predicted):", pair_options)
        if sel_pair != "All":
            t_lbl, p_lbl = sel_pair.split(" → ")
            err_df = err_df[(err_df["true_sentiment"] == t_lbl) & (err_df["predicted_sentiment"] == p_lbl)]
        st.dataframe(err_df, height=280)
