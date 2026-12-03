import os
import re
import html
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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
    .main-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.92rem;
        color: #dbeafe;
    }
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
    .metric-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f294a;
    }
    .metric-lbl {
        font-size: 0.78rem;
        color: #475569;
    }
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
        script_type = "Pure Amharic (Ethiopic Script)"
        w_amh = 0.70
    elif has_ethiopic and has_latin:
        script_type = "Code-Switched (Amharic + Latin/English)"
        w_amh = 0.50
    else:
        script_type = "English / Romanized Amharic / Emoji"
        w_amh = 0.00

    xlmr_res = query_hf_api(XLMR_MODEL, cleaned, hf_token)
    amh_res = query_hf_api(AMH_MODEL, cleaned, hf_token) if has_ethiopic else None

    if xlmr_res:
        p_xlmr = np.array([
            xlmr_res.get("negative", xlmr_res.get("label_0", 0.0)),
            xlmr_res.get("neutral", xlmr_res.get("label_1", 0.0)),
            xlmr_res.get("positive", xlmr_res.get("label_2", 0.0)),
        ])
        p_xlmr = p_xlmr / np.sum(p_xlmr)
        mode = "Live Transformer Ensemble (HF Inference API)"
    else:
        p_xlmr = fallback_lexicon_scores(cleaned)
        mode = "Script-Aware Simplex Scorer (Enter HF Token in Sidebar for Live Cloud Transformer Weights)"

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
    labels = ["Negative", "Neutral", "Positive"]
    pred_label = labels[int(np.argmax(p_hybrid))]

    return {
        "cleaned_text": cleaned,
        "script_type": script_type,
        "w_amh": w_amh,
        "probs": {"Negative": float(p_hybrid[0]), "Neutral": float(p_hybrid[1]), "Positive": float(p_hybrid[2])},
        "predicted_sentiment": pred_label,
        "mode": mode,
    }


# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏛️ Addis Ababa University")
    st.caption("College of Technology and Built Environment")
    st.markdown("---")
    st.markdown("**Group Members:**")
    st.markdown(
        "1. **Kalkidan Zenebe** (`GSR/3488/19`)\n"
        "2. **Fitsum Asegahegn** (`GSR/4688/19`)\n"
        "3. **Feven Gurju** (`GSR/8812/19`)"
    )
    st.markdown("---")
    st.markdown("**Project:** Unsupervised NLP & Sentiment Clustering")
    st.markdown("**Target Domain:** Commercial Bank of Ethiopia (CBE)")
    st.markdown("---")
    hf_token_input = st.text_input(
        "Hugging Face API Token (Optional)",
        type="password",
        help="Optional: Enter a free Hugging Face token to run live cloud transformer inference in Tab 1.",
    )
    st.info(
        "**Pipeline Summary:**\n"
        "- Raw Comments: `8,113` (`1,093` videos)\n"
        "- Cleaned Corpus: `7,332`\n"
        "- Silhouette Gain: `0.0781 → 0.5810`\n"
        "- Validation Acc: `73.67%` (`n=300`)"
    )

# -----------------------------------------------------------------------------
# HEADER & KPI STRIP
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🏦 Unsupervised Sentiment Clustering of Multilingual CBE YouTube Comments</h1>
        <p>Addis Ababa University • Script-Aware Hybrid Representation (Amharic-BERT + XLM-RoBERTa) • External Validation</p>
        <div class="team-strip">
            Group Members: &nbsp; 1. Kalkidan Zenebe (GSR/3488/19) &nbsp;|&nbsp; 2. Fitsum Asegahegn (GSR/4688/19) &nbsp;|&nbsp; 3. Feven Gurju (GSR/8812/19)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown('<div class="metric-card"><div class="metric-val">7,332</div><div class="metric-lbl">Cleaned Multilingual Comments</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="metric-card"><div class="metric-val">0.5810</div><div class="metric-lbl">K-Means Silhouette (vs 0.0781 Baseline)</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown('<div class="metric-card"><div class="metric-val">73.67%</div><div class="metric-lbl">Human Validation Accuracy (n=300)</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown('<div class="metric-card"><div class="metric-val">0.74 / 0.84</div><div class="metric-lbl">Macro F1 / Positive Class F1</div></div>', unsafe_allow_html=True)

st.write("")

# -----------------------------------------------------------------------------
# NAVIGATION TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Live Sentiment Demo",
    "📊 2. Corpus & Cluster Explorer",
    "⚖️ 3. Feature Pivot & Algorithm Benchmark",
    "✅ 4. Human Validation & Error Analysis",
])

# =============================================================================
# TAB 1: LIVE INTERACTIVE SENTIMENT DEMO
# =============================================================================
with tab1:
    st.subheader("Test Any CBE Comment in Real Time")
    st.write("Enter a comment in **Amharic (Ge'ez)**, **English**, **Romanized Amharic**, or **Code-Switched text** to output **Positive**, **Neutral**, and **Negative** probabilities.")

    presets = {
        "Custom Input...": "",
        "Positive (Amharic + Emoji)": "የንግድ ባንክ ሞባይል ባንኪንግ በጣም ምርጥ ነው እናመሰግናለን 👍",
        "Positive (English Praise)": "The unsung pillar of the nation, Commercial Bank of Ethiopia! Amazing mobile app.",
        "Neutral (Customer Support Question)": "ከሃገር ዉጭ ያለነው ፈይዳ መታወቂያ የለንም ምን ማደረግ አለበን?",
        "Neutral (Romanized Amharic Inquiry)": "Block kale endate neu memelese michaleu?",
        "Negative (Code-Switched Criticism)": "የዛሬው እንግዳ ደግሞ ከየት የመጣ ነው? What he says is nonesense",
        "Negative (Banking Glitch Complaint)": "የራሳችን ብር እንኳን ወጪ አድርገን መጠቀም ያልቻልንበት ባንክ የብሮክራሲ ችግር የተንሰራፍበት",
    }

    selected_preset = st.selectbox("Choose a sample CBE comment or type your own below:", list(presets.keys()))
    user_text = st.text_area(
        "Comment Text:",
        value=presets[selected_preset] if selected_preset != "Custom Input..." else "የንግድ ባንክ ሞባይል ባንኪንግ በጣም ምርጥ ነው እናመሰግናለን 👍",
        height=95,
    )

    if st.button("Analyze Sentiment Cluster", type="primary"):
        if not user_text.strip():
            st.warning("Please enter a comment first.")
        else:
            with st.spinner("Running Script-Aware Hybrid Ensemble..."):
                res = predict_hybrid_sentiment(user_text, hf_token_input)

            pred = res["predicted_sentiment"]
            p_pos = res["probs"]["Positive"]
            p_neu = res["probs"]["Neutral"]
            p_neg = res["probs"]["Negative"]
            badge_color = {"Positive": "#16a34a", "Neutral": "#475569", "Negative": "#dc2626"}[pred]

            st.markdown(
                f"""
                <div style="padding:1rem 1.2rem; border-radius:8px; border-left:6px solid {badge_color}; background:#f8fafc; margin-bottom:1rem;">
                    <div style="font-size:0.82rem; color:#64748b;">PREDICTED SENTIMENT CLUSTER</div>
                    <div style="font-size:1.75rem; font-weight:800; color:{badge_color};">{pred.upper()}</div>
                    <div style="margin-top:0.35rem; font-size:0.88rem;">
                        <b>Detected Script:</b> {res['script_type']} &nbsp;|&nbsp;
                        <b>Amharic-BERT Weight (w_amh):</b> {res['w_amh']:.2f} &nbsp;|&nbsp;
                        <b>XLM-R Weight:</b> {1 - res['w_amh']:.2f}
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
                color_discrete_map={"Positive": "#16a34a", "Neutral": "#64748b", "Negative": "#dc2626"},
                title="3D Sentiment Simplex Probability Vector",
            )
            fig_prob.update_layout(yaxis_range=[0, 1.08], showlegend=False, height=290)
            st.plotly_chart(fig_prob, use_container_width=True)
            st.caption(f"Engine: {res['mode']}")

# =============================================================================
# TAB 2: CORPUS & CLUSTER EXPLORER
# =============================================================================
with tab2:
    st.subheader("Interactive Corpus & Sentiment Simplex Explorer (N = 7,332)")
    if df_clust.empty:
        st.error("`clustered_cbe_comments.csv` not found in repository root.")
    else:
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            sent_filter = st.multiselect(
                "Filter by Predicted Sentiment:",
                ["Positive", "Neutral", "Negative"],
                default=["Positive", "Neutral", "Negative"],
            )
        with col_f2:
            top_langs = df_clust["language"].value_counts().head(8).index.tolist()
            lang_filter = st.multiselect("Filter by Detected Language (Top 8):", ["All"] + top_langs, default=["All"])
        with col_f3:
            search_kw = st.text_input("Search Keyword (Amharic or English):", "")

        filtered = df_clust[df_clust["predicted_sentiment"].isin(sent_filter)].copy()
        if "All" not in lang_filter and lang_filter:
            filtered = filtered[filtered["language"].isin(lang_filter)]
        if search_kw.strip():
            filtered = filtered[filtered["cleaned_text"].str.contains(search_kw.strip(), case=False, na=False)]

        st.markdown(f"**Showing `{len(filtered):,}` matching comments** (out of `{len(df_clust):,}`)")

        g1, g2 = st.columns([1, 1.35])
        with g1:
            dist = df_clust["predicted_sentiment"].value_counts().reset_index()
            dist.columns = ["Sentiment", "Count"]
            fig_pie = px.pie(
                dist,
                names="Sentiment",
                values="Count",
                hole=0.45,
                color="Sentiment",
                color_discrete_map={"Negative": "#dc2626", "Neutral": "#64748b", "Positive": "#16a34a"},
                title="Full Corpus Sentiment Distribution (N = 7,332)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with g2:
            sample_plot = filtered.sample(n=min(1500, len(filtered)), random_state=42) if len(filtered) > 0 else filtered
            fig_scat = px.scatter(
                sample_plot,
                x="prob_neg",
                y="prob_pos",
                color="predicted_sentiment",
                hover_data=["cleaned_text", "language"],
                color_discrete_map={"Negative": "#dc2626", "Neutral": "#64748b", "Positive": "#16a34a"},
                title="2D Sentiment Simplex Projection: P(Negative) vs P(Positive)",
                labels={"prob_neg": "P(Negative)", "prob_pos": "P(Positive)"},
                opacity=0.65,
            )
            st.plotly_chart(fig_scat, use_container_width=True)

        st.markdown("#### Representative K-Medoids Cluster Exemplars")
        m1, m2, m3 = st.columns(3)
        m1.success("**Positive Medoid** `(0.03, 0.08, 0.89)`\n\n*\"Mesha Allah Allahdulila\"*")
        m2.info("**Neutral Medoid** `(0.18, 0.58, 0.24)`\n\n*\"Enameseginalen\"*")
        m3.error("**Negative Medoid** `(0.71, 0.23, 0.07)`\n\n*\"የዛሬው እንግዳ ደግሞ ከየት የመጣ ነው? What he says is nonesense\"*")

        st.markdown("#### Comment Records Table")
        display_cols = [c for c in ["comment_id", "cleaned_text", "language", "source_platform", "prob_pos", "prob_neu", "prob_neg", "predicted_sentiment"] if c in filtered.columns]
        st.dataframe(filtered[display_cols].head(250), use_container_width=True, height=340)

# =============================================================================
# TAB 3: FEATURE PIVOT & ALGORITHM BENCHMARK
# =============================================================================
with tab3:
    st.subheader("Experimental Pivot & Clustering Algorithm Comparison")
    st.markdown(
        """
        1. **Baseline Failure (`MiniLM-L12-v2` Topic Embeddings):** General 384D embeddings achieved a Silhouette Score of only **`0.0781`**, grouping comments by utterance length (Cluster 1 mean = `4.82` words vs. Cluster 2 mean = `14.53` words) rather than sentiment polarity.
        2. **Feature Engineering Pivot (`Amharic-BERT + XLM-RoBERTa`):** Projecting comments onto a script-weighted 3D sentiment simplex `[P(Neg), P(Neu), P(Pos)]` boosted $k=3$ Silhouette separation more than **7-fold** to **`0.5810`**.
        """
    )

    c_left, c_right = st.columns(2)
    with c_left:
        k_df = pd.DataFrame({
            "k": [2, 3, 4, 5, 6],
            "Inertia": [973.76, 377.99, 253.31, 178.57, 134.94],
            "Silhouette": [0.5020, 0.5810, 0.5317, 0.5223, 0.5023],
        })
        fig_k = px.line(
            k_df, x="k", y="Silhouette", markers=True,
            title="Silhouette Score vs. Cluster Count k (Peak at k = 3)",
        )
        fig_k.add_vline(x=3, line_dash="dash", line_color="#dc2626")
        st.plotly_chart(fig_k, use_container_width=True)

    with c_right:
        algo_df = pd.DataFrame({
            "Algorithm": ["K-Means (k=3)", "K-Medoids (FasterPAM)", "Agglomerative (Ward)"],
            "Silhouette (↑)": [0.5810, 0.5789, 0.5416],
            "Davies-Bouldin (↓)": [0.5821, 0.5839, 0.6101],
            "Calinski-Harabasz (↑)": [15153.92, 14962.11, 12780.23],
        })
        st.markdown("#### Internal Validity Metrics Table")
        st.dataframe(algo_df, use_container_width=True)
        fig_algo = px.bar(
            algo_df, x="Algorithm", y=["Silhouette (↑)", "Davies-Bouldin (↓)"],
            barmode="group", title="Silhouette (↑) vs Davies-Bouldin (↓) Across Models",
        )
        st.plotly_chart(fig_algo, use_container_width=True)

# =============================================================================
# TAB 4: EXTERNAL HUMAN VALIDATION & ERROR ANALYSIS
# =============================================================================
with tab4:
    st.subheader("Stratified Ground-Truth Human Validation (n = 300)")
    if df_val.empty:
        st.error("`validation_sample_300.csv` not found in repository root.")
    else:
        y_true = df_val["true_sentiment"]
        y_pred = df_val["predicted_sentiment"]
        acc = accuracy_score(y_true, y_pred)

        v1, v2 = st.columns([1.05, 1.25])
        with v1:
            cm = confusion_matrix(y_true, y_pred, labels=["Negative", "Neutral", "Positive"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Negative", "Neutral", "Positive"],
                y=["Negative", "Neutral", "Positive"],
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Cluster", y="Human Ground-Truth", color="Count"),
                title=f"Confusion Matrix (Accuracy = {acc:.2%}, 221/300)",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with v2:
            rep = classification_report(y_true, y_pred, labels=["Negative", "Neutral", "Positive"], output_dict=True)
            rep_df = pd.DataFrame(rep).transpose().loc[["Negative", "Neutral", "Positive", "macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
            rep_df["support"] = rep_df["support"].astype(int)
            st.markdown("#### Classification Report")
            st.dataframe(rep_df.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}), use_container_width=True)

            st.warning(
                "**Diagnostic Error Insight:** Only **8 / 300** cases flipped opposite polarities (`3` Neg→Pos, `5` Pos→Neg). "
                "The primary confusion is **`29` true Neutral comments predicted as Negative**—mostly customer support questions "
                "about blocked accounts, PIN resets, or Fayda ID linking containing problem keywords."
            )

        st.markdown("#### Inspect Misclassified Validation Comments")
        err_df = df_val[df_val["true_sentiment"] != df_val["predicted_sentiment"]].copy()
        pair_options = ["All Misclassifications"] + sorted((err_df["true_sentiment"] + " → " + err_df["predicted_sentiment"]).unique().tolist())
        sel_pair = st.selectbox("Filter Error Type (Ground-Truth → Predicted):", pair_options)
        if sel_pair != "All Misclassifications":
            t_lbl, p_lbl = sel_pair.split(" → ")
            err_df = err_df[(err_df["true_sentiment"] == t_lbl) & (err_df["predicted_sentiment"] == p_lbl)]
        st.dataframe(err_df, use_container_width=True, height=280)
