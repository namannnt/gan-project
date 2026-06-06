"""
DP-GAN Research Dashboard
Privacy-Preserving Synthetic Medical Data Generation
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DP-GAN Medical Data Synthesis",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3d);
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
    .metric-label { font-size: 0.85rem; color: #90a4ae; margin-top: 4px; }
    .section-header {
        border-left: 4px solid #4fc3f7;
        padding-left: 12px;
        margin: 20px 0 10px 0;
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e0e0;
    }
    .privacy-badge-low    { background:#1b5e20; color:#a5d6a7; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
    .privacy-badge-medium { background:#e65100; color:#ffcc80; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
    .privacy-badge-high   { background:#b71c1c; color:#ef9a9a; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 500; }
    div[data-testid="stSidebarContent"] { background: #131720; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────
MODELS = {
    "synthetic_baseline.csv":  {"label": "Baseline CTGAN", "epsilon": "No DP",  "sigma": None,  "color": "#4fc3f7"},
    "synthetic_dp_0_5.csv":    {"label": "DP-GAN  σ=0.5",  "epsilon": "86.37",  "sigma": 0.5,   "color": "#81c784"},
    "synthetic_dp_1_0.csv":    {"label": "DP-GAN  σ=1.0",  "epsilon": "11.36",  "sigma": 1.0,   "color": "#ffb74d"},
    "synthetic_dp_2_0.csv":    {"label": "DP-GAN  σ=2.0",  "epsilon": "3.87",   "sigma": 2.0,   "color": "#f06292"},
    "synthetic_dp_5_0.csv":    {"label": "DP-GAN  σ=5.0",  "epsilon": "1.30",   "sigma": 5.0,   "color": "#ce93d8"},
}

RESULTS = pd.DataFrame([
    {"Model": "Baseline CTGAN", "Epsilon": "No DP", "TSTR Acc": 0.622, "TSTR AUC": 0.741,
     "Utility Ratio": 0.881, "JSD": 0.103, "Wasserstein": 0.015, "Correlation": 0.924,
     "MIA Acc": 0.551, "Leakage": 0.102, "Risk": "LOW",  "eps_num": 999},
    {"Model": "DP-GAN σ=0.5",  "Epsilon": "86.37", "TSTR Acc": 0.505, "TSTR AUC": 0.500,
     "Utility Ratio": 0.716, "JSD": 0.318, "Wasserstein": 0.033, "Correlation": 0.915,
     "MIA Acc": 0.552, "Leakage": 0.103, "Risk": "LOW",  "eps_num": 86.37},
    {"Model": "DP-GAN σ=1.0",  "Epsilon": "11.36", "TSTR Acc": 0.556, "TSTR AUC": 0.722,
     "Utility Ratio": 0.788, "JSD": 0.364, "Wasserstein": 0.034, "Correlation": 0.890,
     "MIA Acc": 0.538, "Leakage": 0.076, "Risk": "LOW",  "eps_num": 11.36},
    {"Model": "DP-GAN σ=2.0",  "Epsilon": "3.87",  "TSTR Acc": 0.504, "TSTR AUC": 0.619,
     "Utility Ratio": 0.714, "JSD": 0.416, "Wasserstein": 0.038, "Correlation": 0.850,
     "MIA Acc": 0.546, "Leakage": 0.093, "Risk": "LOW",  "eps_num": 3.87},
    {"Model": "DP-GAN σ=5.0",  "Epsilon": "1.30",  "TSTR Acc": 0.505, "TSTR AUC": 0.566,
     "Utility Ratio": 0.716, "JSD": 0.496, "Wasserstein": 0.064, "Correlation": 0.668,
     "MIA Acc": 0.546, "Leakage": 0.091, "Risk": "LOW",  "eps_num": 1.30},
])

TRTR_ACC = 0.706
TRTR_AUC = 0.765

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔐 DP-GAN Dashboard")
    st.markdown("**Privacy-Preserving Synthetic Medical Data**")
    st.divider()
    page = st.radio("Navigation", [
        "🏠  Overview",
        "📊  Dataset & EDA",
        "🤖  Synthetic Data",
        "⚡  Generate Data",
        "📈  Privacy-Utility Tradeoff",
        "🛡️  Privacy Audit (MIA)",
        "🔢  Privacy Proof",
        "🏗️  Architecture",
        "📋  Full Results Table",
    ], label_visibility="collapsed")
    st.divider()
    st.markdown("**Dataset**")
    st.caption("Kaggle Cardiovascular Disease")
    st.markdown("**Records**")
    st.caption("68,638 patients · 11 features")
    st.markdown("**Hardware**")
    st.caption("NVIDIA RTX 4060 Laptop GPU")
    st.markdown("**Framework**")
    st.caption("PyTorch · Opacus · CTGAN")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("# 🔐 Privacy-Preserving Synthetic Medical Data")
    st.markdown("### Differentially Private GAN for Cardiovascular Data Synthesis")
    st.divider()

    # Top metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, "68,638",  "Patient Records"),
        (c2, "11",      "Clinical Features"),
        (c3, "5",       "Models Trained"),
        (c4, "ε = 1.30","Best Privacy Budget"),
        (c5, "88.1%",   "Best Utility Ratio"),
    ]
    for col, val, label in metrics:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Pipeline
    st.markdown('<div class="section-header">Research Pipeline</div>', unsafe_allow_html=True)
    p1, p2, p3, p4, p5 = st.columns(5)
    steps = [
        (p1, "📦", "Phase 1", "Data Loading & EDA", "#1e3a5f"),
        (p2, "⚙️", "Phase 2", "Preprocessing Pipeline", "#1a3a2a"),
        (p3, "🤖", "Phase 3", "Baseline CTGAN", "#3a2a1a"),
        (p4, "🔐", "Phase 4", "DP-GAN Training", "#3a1a2a"),
        (p5, "📊", "Phase 5-6", "Evaluation & Analysis", "#2a1a3a"),
    ]
    for col, icon, phase, desc, bg in steps:
        col.markdown(f"""
        <div style="background:{bg};border-radius:10px;padding:15px;text-align:center;height:110px;">
            <div style="font-size:1.8rem">{icon}</div>
            <div style="font-weight:700;color:#e0e0e0;font-size:0.85rem">{phase}</div>
            <div style="color:#90a4ae;font-size:0.75rem;margin-top:4px">{desc}</div>
            <div style="color:#4fc3f7;font-size:0.7rem;margin-top:6px">✅ Complete</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Results summary
    st.markdown('<div class="section-header">Privacy-Utility Summary</div>', unsafe_allow_html=True)
    display = RESULTS[["Model","Epsilon","TSTR Acc","Utility Ratio","Correlation","MIA Acc","Risk"]].copy()
    st.dataframe(
        display.style
        .background_gradient(subset=["Utility Ratio","Correlation"], cmap="Greens")
        .background_gradient(subset=["MIA Acc"], cmap="RdYlGn_r")
        .format({"TSTR Acc":"{:.3f}","Utility Ratio":"{:.3f}","Correlation":"{:.3f}","MIA Acc":"{:.3f}"}),
        use_container_width=True, hide_index=True
    )

    st.info("**Optimal Model:** DP-GAN σ=1.0 — ε=11.36 | Utility Ratio 78.8% | Correlation 0.890 | MIA Risk LOW")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATASET & EDA
# ══════════════════════════════════════════════════════════════════════════
elif "EDA" in page:
    st.markdown("# 📊 Dataset & Exploratory Data Analysis")
    st.divider()

    if not os.path.exists("data/raw/heart_disease.csv"):
        st.error("Dataset not found. Run: python download_data.py")
        st.stop()

    df = pd.read_csv("data/raw/heart_disease.csv")

    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("No Disease (0)", f"{(df['target']==0).sum():,}", f"{(df['target']==0).mean()*100:.1f}%")
    c3.metric("Disease (1)", f"{(df['target']==1).sum():,}", f"{(df['target']==1).mean()*100:.1f}%")
    c4.metric("Missing Values", df.isnull().sum().sum())

    st.divider()
    tab1, tab2, tab3 = st.tabs(["Feature Distributions", "Correlation Heatmap", "Raw Data"])

    with tab1:
        feat = st.selectbox("Select Feature", [c for c in df.columns if c != "target"])
        fig = px.histogram(df, x=feat, color="target", barmode="overlay", nbins=40,
                           color_discrete_map={0:"#4fc3f7", 1:"#f06292"},
                           labels={"target":"Diagnosis", feat: feat},
                           title=f"Distribution of {feat} by Cardiovascular Disease Status")
        fig.update_layout(
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", legend_title="0=No Disease, 1=Disease",
            height=420
        )
        st.plotly_chart(fig, use_container_width=True)

        # EDA plots from file
        if os.path.exists("results/plots/01_feature_distributions.png"):
            st.markdown('<div class="section-header">All Feature Distributions</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            plots = [
                ("results/plots/01_feature_distributions.png", "Feature Distributions"),
                ("results/plots/02_target_distribution.png",   "Target Distribution"),
                ("results/plots/03_correlation_heatmap.png",   "Correlation Heatmap"),
                ("results/plots/04_features_vs_target.png",    "Features vs Target"),
            ]
            for i, (path, title) in enumerate(plots):
                if os.path.exists(path):
                    (c1 if i % 2 == 0 else c2).image(path, caption=title, use_container_width=True)

    with tab2:
        corr = df.corr().round(3)
        fig2 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, title="Feature Correlation Matrix",
                         aspect="auto")
        fig2.update_layout(
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=500
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 of {len(df):,} records")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 3 — SYNTHETIC DATA
# ══════════════════════════════════════════════════════════════════════════
elif "Synthetic" in page:
    st.markdown("# 🤖 Synthetic Data Explorer")
    st.divider()

    model_choice = st.selectbox(
        "Select Model",
        list(MODELS.keys()),
        format_func=lambda x: f"{MODELS[x]['label']}  (ε = {MODELS[x]['epsilon']})"
    )
    info = MODELS[model_choice]
    syn_path  = f"data/synthetic/{model_choice}"
    real_path = "data/processed_scaled/X_train_scaled.csv"

    if not os.path.exists(syn_path):
        st.error(f"File not found: {syn_path}")
        st.stop()

    real = pd.read_csv(real_path)
    syn  = pd.read_csv(syn_path).drop(columns=["target"], errors="ignore")
    common = [c for c in real.columns if c in syn.columns]

    # Model info banner
    row = RESULTS[RESULTS["Model"].str.contains(info["label"].strip())]
    if not row.empty:
        r = row.iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Privacy Budget ε", info["epsilon"])
        c2.metric("TSTR Accuracy",    f"{r['TSTR Acc']:.3f}")
        c3.metric("Utility Ratio",    f"{r['Utility Ratio']:.3f}")
        c4.metric("Correlation",      f"{r['Correlation']:.3f}")
        c5.metric("MIA Risk",         r["Risk"])

    st.divider()

    feat = st.selectbox("Compare Feature", common)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=real[feat], name="Real Data", opacity=0.65,
                               marker_color="#4fc3f7", nbinsx=40))
    fig.add_trace(go.Histogram(x=syn[feat],  name="Synthetic", opacity=0.65,
                               marker_color=info["color"], nbinsx=40))
    fig.update_layout(
        barmode="overlay", title=f"{feat}: Real vs Synthetic Distribution",
        xaxis_title=feat, yaxis_title="Count",
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
        font_color="#e0e0e0", legend=dict(bgcolor="#252a3d"),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Real Data Statistics**")
        st.dataframe(real[common].describe().round(4), use_container_width=True)
    with c2:
        st.markdown("**Synthetic Data Statistics**")
        st.dataframe(syn[common].describe().round(4), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# PAGE 4 — GENERATE DATA
# ══════════════════════════════════════════════════════════════════════════
elif "Generate" in page:
    st.markdown("# ⚡ Generate Synthetic Data")
    st.markdown("Train a new model or generate samples from an existing trained model.")
    st.divider()

    tab1, tab2 = st.tabs(["🎲 Generate from Saved Model", "🏋️ Train New DP-GAN"])

    # ── Tab 1: Generate from saved model ──────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">Generate Samples from Trained Model</div>', unsafe_allow_html=True)

        saved_models = {}
        if os.path.exists("models/saved"):
            label_map = {
                "ctgan_baseline.pkl":    "Baseline CTGAN (No Privacy)",
                "dpgan2_noise_0_5.pt":   "DP-GAN σ=0.5  (ε=86.37)",
                "dpgan2_noise_1_0.pt":   "DP-GAN σ=1.0  (ε=11.36) ⭐ Optimal",
                "dpgan2_noise_2_0.pt":   "DP-GAN σ=2.0  (ε=3.87)",
                "dpgan2_noise_5_0.pt":   "DP-GAN σ=5.0  (ε=1.30)  Strongest Privacy",
            }
            for f in sorted(os.listdir("models/saved")):
                if f.endswith((".pkl", ".pt")) and f in label_map:
                    saved_models[f] = label_map[f]

        if not saved_models:
            st.warning("No saved models found. Train a model first using the tab above.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                chosen   = st.selectbox("Select Model", list(saved_models.keys()),
                                        format_func=lambda x: saved_models[x])
                n_samples = st.slider("Number of Samples", 100, 70000, 10000, step=500)
                out_name  = st.text_input("Output filename",
                                          value=f"synthetic_{chosen.replace('.pkl','').replace('.pt','')}_generated.csv")

            with col2:
                mtype = "CTGAN" if chosen.endswith(".pkl") else "DP-GAN"
                st.markdown(f"**Model:** {saved_models[chosen]}")
                st.markdown(f"**Type:** {mtype}")
                st.markdown(f"**Output:** `data/synthetic/{out_name}`")
                if mtype == "CTGAN":
                    st.info("No privacy constraints — highest fidelity synthetic data.")
                else:
                    st.info("DP-SGD trained — formal (ε,δ)-differential privacy guarantee.")

            if st.button("🎲 Generate Samples", type="primary", use_container_width=True):
                with st.spinner(f"Generating {n_samples:,} samples..."):
                    try:
                        import sys, torch
                        sys.path.insert(0, os.getcwd())
                        out_path = f"data/synthetic/{out_name}"
                        os.makedirs("data/synthetic", exist_ok=True)

                        if mtype == "CTGAN":
                            import joblib
                            from utils.inverse_transform import inverse_transform
                            model = joblib.load(f"models/saved/{chosen}")
                            df_syn = model.sample(n_samples)
                            df_syn = inverse_transform(df_syn)
                            df_syn.to_csv(out_path, index=False)

                        else:
                            from dp.dp_gan import Generator
                            import pandas as pd, torch.nn as nn
                            cols  = pd.read_csv("data/processed_scaled/X_train_scaled.csv", nrows=0).columns.tolist()
                            n_feat = len(cols)

                            # Load state dict and detect architecture
                            state = torch.load(f"models/saved/{chosen}", map_location="cpu")
                            keys  = list(state.keys())

                            if any(k.startswith("model.") for k in keys):
                                # Old architecture: simple Sequential with model.X keys
                                # Infer output dim from last linear layer
                                last_w = [k for k in keys if k.endswith(".weight")][-1]
                                out_dim = state[last_w].shape[0]
                                latent  = state[keys[0]].shape[1]
                                G = nn.Sequential(
                                    nn.Linear(latent, 128), nn.ReLU(),
                                    nn.Linear(128, 128),    nn.ReLU(),
                                    nn.Linear(128, out_dim),
                                )
                                # Remap keys: model.X -> X
                                new_state = {k.replace("model.", ""): v for k, v in state.items()}
                                G.load_state_dict(new_state)
                            else:
                                # New architecture: Generator class with net.X keys
                                G = Generator(128, n_feat)
                                G.load_state_dict(state)

                            G.eval()
                            parts = []
                            latent_dim = list(state.values())[0].shape[1] if any(k.startswith("model.") for k in keys) else 128
                            with torch.no_grad():
                                for i in range(0, n_samples, 10000):
                                    n = min(10000, n_samples - i)
                                    parts.append(G(torch.randn(n, latent_dim)).numpy())
                            import numpy as np
                            syn_arr = np.concatenate(parts)
                            df_syn = pd.DataFrame(syn_arr[:, :n_feat], columns=cols)
                            from utils.inverse_transform import inverse_transform
                            df_syn = inverse_transform(df_syn)
                            df_syn.to_csv(out_path, index=False)

                        st.success(f"✅ Generated {n_samples:,} samples → `{out_path}`")
                        st.dataframe(df_syn.head(10), use_container_width=True)

                        csv = df_syn.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download CSV",
                            data=csv,
                            file_name=out_name,
                            mime="text/csv",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error: {e}")

    # ── Tab 2: Train new DP-GAN ────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Train a New DP-GAN Model</div>', unsafe_allow_html=True)
        st.warning("⚠️ Training takes ~10-15 minutes on GPU. Do not close the browser.")

        col1, col2 = st.columns(2)
        with col1:
            sigma   = st.select_slider("Noise Multiplier σ", options=[0.5, 1.0, 2.0, 5.0], value=1.0)
            epochs  = st.slider("Epochs", 50, 500, 300, step=50)
            bs      = st.select_slider("Batch Size", options=[256, 512, 1024], value=512)
        with col2:
            st.markdown("**Privacy Estimate**")
            eps_map = {0.5: "~86", 1.0: "~11", 2.0: "~4", 5.0: "~1.3"}
            st.metric("Expected ε (300 epochs)", eps_map.get(sigma, "?"))
            st.metric("Privacy Level",
                      "Weak" if sigma <= 0.5 else "Medium" if sigma <= 1.0 else "Strong" if sigma <= 2.0 else "Very Strong")
            st.metric("MIA Risk", "LOW (expected)")

        gen_samples = st.slider("Samples to Generate After Training", 1000, 70000, 10000, step=1000)

        if st.button("🏋️ Start Training", type="primary", use_container_width=True):
            with st.spinner(f"Training DP-GAN σ={sigma} for {epochs} epochs... (this will take a while)"):
                try:
                    import sys, torch, torch.nn as nn, pandas as pd, numpy as np
                    sys.path.insert(0, os.getcwd())
                    from dp.dp_gan import Generator, Discriminator, DPGAN

                    model = DPGAN(
                        noise_multiplier=sigma,
                        epochs=epochs,
                        batch_size=bs,
                        latent_dim=128,
                        max_grad_norm=1.0,
                    )
                    epsilon = model.train()
                    df_syn  = model.generate(n_samples=gen_samples)

                    tag = str(sigma).replace(".", "_")
                    st.success(f"✅ Training complete! ε = {epsilon:.4f} (δ=1e-5)")
                    st.metric("Final Privacy Budget ε", f"{epsilon:.4f}")
                    st.dataframe(df_syn.head(10), use_container_width=True)

                    csv = df_syn.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Synthetic CSV",
                        data=csv,
                        file_name=f"synthetic_dp_{tag}_new.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Training error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════
# PAGE 5 — PRIVACY-UTILITY TRADEOFF
# ══════════════════════════════════════════════════════════════════════════
elif "Tradeoff" in page:
    st.markdown("# 📈 Privacy–Utility Tradeoff Analysis")
    st.divider()

    dp = RESULTS[RESULTS["Epsilon"] != "No DP"].copy().sort_values("eps_num")
    baseline = RESULTS[RESULTS["Epsilon"] == "No DP"].iloc[0]
    colors = ["#81c784","#ffb74d","#f06292","#ce93d8"]

    tab1, tab2, tab3 = st.tabs(["Accuracy vs Privacy", "Correlation vs Privacy", "Combined Dashboard"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dp["eps_num"], y=dp["TSTR Acc"],
            mode="lines+markers+text",
            text=dp["Model"], textposition="top center",
            name="DP-GAN Models",
            line=dict(color="#4fc3f7", width=2.5),
            marker=dict(size=12, color=colors)
        ))
        fig.add_hline(y=TRTR_ACC, line_dash="dot", line_color="#ff7043",
                      annotation_text=f"TRTR (Real Data) = {TRTR_ACC}", annotation_font_color="#ff7043")
        fig.add_hline(y=baseline["TSTR Acc"], line_dash="dash", line_color="#4fc3f7",
                      annotation_text=f"Baseline CTGAN = {baseline['TSTR Acc']}", annotation_font_color="#4fc3f7")
        fig.update_layout(
            title="TSTR Accuracy vs Privacy Budget (ε)",
            xaxis_title="Epsilon ε  (← Stronger Privacy | Weaker Privacy →)",
            yaxis_title="TSTR Accuracy",
            xaxis_autorange="reversed",
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=450,
            yaxis=dict(range=[0.45, 0.75])
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("Lower ε = stronger privacy. TRTR (0.706) is the upper bound — trained on real data.")

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=dp["eps_num"], y=dp["Correlation"],
            mode="lines+markers+text",
            text=dp["Model"], textposition="top center",
            name="DP-GAN Models",
            line=dict(color="#81c784", width=2.5),
            marker=dict(size=12, color=colors)
        ))
        fig2.add_hline(y=baseline["Correlation"], line_dash="dash", line_color="#4fc3f7",
                       annotation_text=f"Baseline CTGAN = {baseline['Correlation']}", annotation_font_color="#4fc3f7")
        fig2.update_layout(
            title="Correlation Score vs Privacy Budget (ε)",
            xaxis_title="Epsilon ε  (← Stronger Privacy | Weaker Privacy →)",
            yaxis_title="Correlation Score (1 = Perfect)",
            xaxis_autorange="reversed",
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=450,
            yaxis=dict(range=[0.5, 1.0])
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = make_subplots(rows=1, cols=2,
                             subplot_titles=("TSTR Accuracy vs ε", "Correlation Score vs ε"))
        for metric, line_color, row_col in [
            ("TSTR Acc",    "#4fc3f7", 1),
            ("Correlation", "#81c784", 2)
        ]:
            fig3.add_trace(go.Scatter(
                x=dp["eps_num"], y=dp[metric],
                mode="lines+markers", name=metric,
                line=dict(color=line_color, width=2),
                marker=dict(size=10, color=colors)
            ), row=1, col=row_col)
            fig3.add_hline(y=baseline[metric], line_dash="dash",
                           line_color="#4fc3f7", row=1, col=row_col)

        fig3.update_layout(
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=420,
            showlegend=False,
            title_text="Privacy–Utility Tradeoff Dashboard"
        )
        fig3.update_xaxes(autorange="reversed")
        st.plotly_chart(fig3, use_container_width=True)

        # Saved plots
        if os.path.exists("results/plots/privacy_utility_dashboard.png"):
            st.image("results/plots/privacy_utility_dashboard.png",
                     caption="Generated Tradeoff Plots", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# PAGE 5 — PRIVACY AUDIT
# ══════════════════════════════════════════════════════════════════════════
elif "Audit" in page:
    st.markdown("# 🛡️ Privacy Audit — Membership Inference Attack")
    st.divider()

    st.markdown("""
    **What is a Membership Inference Attack (MIA)?**

    An adversary attempts to determine whether a specific patient's record was used to train the GAN.
    If successful, this constitutes a privacy breach — the attacker can identify real patients from synthetic data.

    | Attack Accuracy | Interpretation |
    |----------------|----------------|
    | ~0.50 | Random guessing → **Perfect Privacy** |
    | 0.50–0.60 | LOW risk — attacker barely better than random |
    | 0.60–0.75 | MEDIUM risk — some information leakage |
    | >0.75 | HIGH risk — significant privacy breach |
    """)

    st.divider()

    mia_data = RESULTS[["Model","Epsilon","MIA Acc","Leakage","Risk"]].copy()

    fig = go.Figure()
    colors_bar = ["#4fc3f7","#81c784","#ffb74d","#f06292","#ce93d8"]
    fig.add_trace(go.Bar(
        x=mia_data["Model"], y=mia_data["MIA Acc"],
        marker_color=colors_bar,
        text=[f"{v:.3f}" for v in mia_data["MIA Acc"]],
        textposition="outside",
        name="Attack Accuracy"
    ))
    fig.add_hline(y=0.5, line_dash="dot", line_color="#ff7043", line_width=2,
                  annotation_text="0.5 = Perfect Privacy (Random Guessing)",
                  annotation_font_color="#ff7043")
    fig.update_layout(
        title="MIA Attack Accuracy per Model",
        yaxis_title="Attack Accuracy",
        yaxis=dict(range=[0.45, 0.65]),
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
        font_color="#e0e0e0", height=420,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Detailed MIA Results**")
        for _, row in mia_data.iterrows():
            badge = f'<span class="privacy-badge-low">LOW</span>' if row["Risk"] == "LOW" \
                    else f'<span class="privacy-badge-high">HIGH</span>'
            st.markdown(
                f"**{row['Model']}** — ε={row['Epsilon']} | "
                f"Attack Acc: `{row['MIA Acc']:.3f}` | "
                f"Leakage: `{row['Leakage']:.3f}` | {badge}",
                unsafe_allow_html=True
            )
            st.progress(float(row["MIA Acc"]) - 0.45, text="")

    with c2:
        st.markdown("**Leakage Score Comparison**")
        fig2 = go.Figure(go.Bar(
            x=mia_data["Model"], y=mia_data["Leakage"],
            marker_color=colors_bar,
            text=[f"{v:.3f}" for v in mia_data["Leakage"]],
            textposition="outside"
        ))
        fig2.update_layout(
            title="Privacy Leakage Score (0=perfect, 1=full leak)",
            yaxis=dict(range=[0, 0.2]),
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=320, showlegend=False
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.success("✅ All models achieve LOW MIA risk — DP-SGD successfully prevents patient identification from synthetic records.")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 7 — PRIVACY PROOF
# ══════════════════════════════════════════════════════════════════════════
elif "Proof" in page:
    st.markdown("# 🔢 Mathematical Privacy Proof")
    st.markdown("Formal (ε, δ)-Differential Privacy guarantee for each DP-GAN model.")
    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "📐 DP Definition",
        "📊 Epsilon Visualization",
        "🧮 Per-Model Proof"
    ])

    # ── Tab 1: DP Definition ──────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">What is Differential Privacy?</div>', unsafe_allow_html=True)
        st.markdown("""
        **Formal Definition (Dwork & Roth, 2014):**

        A randomized mechanism **M** satisfies **(ε, δ)-Differential Privacy** if for any two
        datasets **D** and **D'** differing by exactly one record, and for any output set **S**:
        """)
        st.latex(r"\Pr[M(D) \in S] \leq e^{\varepsilon} \cdot \Pr[M(D') \in S] + \delta")

        st.markdown("""
        **What this means in plain English:**

        If you add or remove **one patient** from the training data, the model's output
        changes by at most a factor of **e^ε**. With probability **(1 - δ)**, no attacker
        can tell whether that patient was in the training set or not.
        """)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**ε (Epsilon) — Privacy Budget**")
            eps_vals = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
            import plotly.graph_objects as go
            import numpy as np
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=eps_vals,
                y=[np.exp(e) for e in eps_vals],
                mode="lines+markers",
                line=dict(color="#4fc3f7", width=2),
                marker=dict(size=8),
                name="e^ε (max probability ratio)"
            ))
            fig.add_hline(y=1.0, line_dash="dot", line_color="#ff7043",
                          annotation_text="e^0 = 1 (perfect privacy)")
            for eps, label in [(1.30, "σ=5.0"), (3.87, "σ=2.0"),
                               (11.36, "σ=1.0"), (86.37, "σ=0.5")]:
                fig.add_vline(x=eps, line_dash="dash", line_color="#81c784",
                              annotation_text=label, annotation_font_size=10)
            fig.update_layout(
                title="e^ε vs Epsilon (lower = stronger privacy)",
                xaxis_title="Epsilon ε", yaxis_title="e^ε (probability ratio bound)",
                plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
                font_color="#e0e0e0", height=350,
                xaxis=dict(range=[0, 20])
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**δ (Delta) — Failure Probability**")
            st.markdown("""
            δ = 10⁻⁵ means:

            The DP guarantee holds with probability **99.999%**.

            Only 1 in 100,000 times could the guarantee fail.

            Our dataset has 54,910 training records.
            δ = 1e-5 << 1/54,910 ✅

            This satisfies the standard requirement:
            **δ << 1/n** where n = dataset size.
            """)
            st.metric("Dataset size (n)", "54,910")
            st.metric("Our δ", "1 × 10⁻⁵")
            st.metric("1/n", f"{1/54910:.2e}")
            st.success("δ << 1/n ✅ Standard requirement satisfied")

    # ── Tab 2: Epsilon Visualization ──────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Privacy Budget Consumption During Training</div>', unsafe_allow_html=True)

        import pandas as pd
        # Simulated epsilon growth per epoch (based on RDP accountant formula)
        epochs_range = list(range(0, 301, 25))

        fig2 = go.Figure()
        colors_eps = {"σ=0.5": "#81c784", "σ=1.0": "#ffb74d",
                      "σ=2.0": "#f06292", "σ=5.0": "#ce93d8"}
        final_eps  = {"σ=0.5": 86.37, "σ=1.0": 11.36, "σ=2.0": 3.87, "σ=5.0": 1.30}

        for label, final in final_eps.items():
            # Approximate linear growth of epsilon with epochs
            eps_curve = [final * (e / 300) for e in epochs_range]
            fig2.add_trace(go.Scatter(
                x=epochs_range, y=eps_curve,
                mode="lines", name=label,
                line=dict(color=colors_eps[label], width=2)
            ))

        fig2.update_layout(
            title="Privacy Budget (ε) Consumed vs Training Epochs",
            xaxis_title="Epochs", yaxis_title="Epsilon ε (lower = more private)",
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=400,
            legend=dict(bgcolor="#252a3d")
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("As training progresses, more privacy budget is consumed. Stopping earlier = lower ε = stronger privacy.")

        st.divider()
        st.markdown('<div class="section-header">DP-SGD Mechanism: How Noise Protects Privacy</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Step 1: Per-Sample Gradient Clipping**")
            st.latex(r"\tilde{g}_i = g_i \cdot \min\left(1, \frac{C}{\|g_i\|_2}\right)")
            st.markdown("Clips each patient's gradient to max norm C=1.0. Limits how much any single patient can influence the model.")

            st.markdown("**Step 2: Gaussian Noise Addition**")
            st.latex(r"\tilde{g} = \frac{1}{B}\left(\sum_i \tilde{g}_i + \mathcal{N}(0, \sigma^2 C^2 \mathbf{I})\right)")
            st.markdown("Adds random noise proportional to σ. Makes it impossible to reverse-engineer individual gradients.")

        with col2:
            st.markdown("**Step 3: Privacy Accounting (RDP)**")
            st.latex(r"D_\alpha(M(D) \| M(D')) \leq \frac{\alpha}{2\sigma^2}")
            st.markdown("Rényi Differential Privacy tracks cumulative privacy cost across all training steps.")

            st.markdown("**Step 4: Convert RDP → (ε, δ)-DP**")
            st.latex(r"\varepsilon = \min_\alpha \left( D_\alpha + \frac{\log(1/\delta)}{\alpha - 1} \right)")
            st.markdown("Final epsilon computed by Opacus after all 300 epochs.")

    # ── Tab 3: Per-Model Proof ─────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-header">Per-Model Privacy Certificate</div>', unsafe_allow_html=True)

        models_proof = [
            {"Model": "DP-GAN σ=0.5", "σ": 0.5,  "ε": 86.37, "δ": "1×10⁻⁵",
             "C": 1.0, "Epochs": 300, "Batch": 512, "n": 54910,
             "Guarantee": "Pr[M(D)∈S] ≤ e^86.37 · Pr[M(D')∈S] + 1e-5",
             "Level": "Weak"},
            {"Model": "DP-GAN σ=1.0", "σ": 1.0,  "ε": 11.36, "δ": "1×10⁻⁵",
             "C": 1.0, "Epochs": 300, "Batch": 512, "n": 54910,
             "Guarantee": "Pr[M(D)∈S] ≤ e^11.36 · Pr[M(D')∈S] + 1e-5",
             "Level": "Medium ⭐"},
            {"Model": "DP-GAN σ=2.0", "σ": 2.0,  "ε": 3.87,  "δ": "1×10⁻⁵",
             "C": 1.0, "Epochs": 300, "Batch": 512, "n": 54910,
             "Guarantee": "Pr[M(D)∈S] ≤ e^3.87 · Pr[M(D')∈S] + 1e-5",
             "Level": "Strong"},
            {"Model": "DP-GAN σ=5.0", "σ": 5.0,  "ε": 1.30,  "δ": "1×10⁻⁵",
             "C": 1.0, "Epochs": 300, "Batch": 512, "n": 54910,
             "Guarantee": "Pr[M(D)∈S] ≤ e^1.30 · Pr[M(D')∈S] + 1e-5",
             "Level": "Very Strong"},
        ]

        selected = st.selectbox("Select Model for Detailed Proof",
                                [m["Model"] for m in models_proof])
        m = next(x for x in models_proof if x["Model"] == selected)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Noise σ",        m["σ"])
        col2.metric("Privacy ε",      m["ε"])
        col3.metric("Failure δ",      m["δ"])
        col4.metric("Privacy Level",  m["Level"])

        st.divider()
        st.markdown("**Formal Privacy Guarantee:**")
        st.latex(
            r"\Pr[M(D) \in S] \leq e^{" + str(m["ε"]) + r"} \cdot \Pr[M(D') \in S] + 10^{-5}"
        )

        st.markdown(f"""
        **Plain English:**
        If we add or remove **any single patient** from the {m['n']:,} training records,
        the probability of any output changes by at most a factor of **e^{m['ε']} = {np.exp(m['ε']):.2f}**.
        This guarantee holds with probability **99.999%** (1 - δ = 1 - 10⁻⁵).

        **Training Parameters:**
        - Gradient clipping norm: C = {m['C']}
        - Noise multiplier: σ = {m['σ']}
        - Epochs: {m['Epochs']}
        - Batch size: {m['Batch']}
        - Training samples: {m['n']:,}
        """)

        st.divider()
        st.markdown("**Why DP Guarantee > MIA Empirical Test:**")
        st.info("""
        Our MIA test showed ~54% attack accuracy (near random). But this only tests ONE specific attack.

        The DP guarantee is **universal** — it holds against ANY attack algorithm, including
        future attacks we haven't thought of yet. No matter how sophisticated the attacker,
        the mathematical bound on privacy leakage is guaranteed by the ε value.

        This is why DP is the gold standard for privacy in machine learning.
        """)

        # Comparison bar
        st.markdown("**e^ε comparison across models:**")
        fig3 = go.Figure(go.Bar(
            x=[m["Model"] for m in models_proof],
            y=[np.exp(min(m["ε"], 20)) for m in models_proof],
            marker_color=["#81c784","#ffb74d","#f06292","#ce93d8"],
            text=[f"e^{m['ε']:.2f}" for m in models_proof],
            textposition="outside"
        ))
        fig3.add_hline(y=1.0, line_dash="dot", line_color="#ff7043",
                       annotation_text="e^0=1 (perfect privacy)")
        fig3.update_layout(
            title="e^ε per Model (lower bar = stronger privacy guarantee)",
            yaxis_title="e^ε (probability ratio bound, capped at e^20)",
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font_color="#e0e0e0", height=380, showlegend=False
        )
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# PAGE 8 — ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════
elif "Architecture" in page:
    st.markdown("# 🏗️ DP-GAN Architecture")
    st.markdown("Visual breakdown of Generator, Discriminator, and the DP-SGD training loop.")
    st.divider()

    import plotly.graph_objects as go

    tab1, tab2, tab3 = st.tabs(["🔄 Training Loop", "⚡ Generator", "🛡️ Discriminator (DP)"])

    # ── Tab 1: Full Training Loop ──────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">DP-GAN Training Loop</div>', unsafe_allow_html=True)

        import plotly.graph_objects as go

        fig = go.Figure()

        # ── Boxes ─────────────────────────────────────────────────────────
        boxes = [
            # (x_center, y_center, width, height, label, sublabel, color)
            (0.08, 0.65, 0.12, 0.18, "RANDOM NOISE", "z ~ N(0,I)\n128-dim",        "#1565c0"),
            (0.28, 0.65, 0.12, 0.18, "GENERATOR",    "G(z)\n128→256→12",           "#1b5e20"),
            (0.50, 0.65, 0.12, 0.18, "FAKE RECORD",  "Synthetic\n12 features",     "#4a148c"),
            (0.72, 0.65, 0.14, 0.18, "DISCRIMINATOR","D(x)\n🔐 DP-SGD",            "#e65100"),
            (0.92, 0.65, 0.12, 0.18, "OUTPUT",       "Real/Fake\n0.0 → 1.0",       "#37474f"),
            (0.50, 0.20, 0.14, 0.18, "REAL DATA",    "54,910 patients\nfrom dataset","#b71c1c"),
        ]

        for xc, yc, w, h, title, sub, color in boxes:
            fig.add_shape(type="rect",
                x0=xc-w/2, y0=yc-h/2, x1=xc+w/2, y1=yc+h/2,
                fillcolor=color, line=dict(color="white", width=1.5),
                layer="below"
            )
            fig.add_annotation(x=xc, y=yc+0.03, text=f"<b>{title}</b>",
                showarrow=False, font=dict(color="white", size=11), align="center"
            )
            fig.add_annotation(x=xc, y=yc-0.04, text=sub,
                showarrow=False, font=dict(color="#cccccc", size=9), align="center"
            )

        # ── Horizontal arrows (top row) ───────────────────────────────────
        for x0, x1, y, label in [
            (0.14, 0.22, 0.65, ""),
            (0.34, 0.44, 0.65, "fake"),
            (0.56, 0.65, 0.65, ""),
            (0.79, 0.86, 0.65, ""),
        ]:
            fig.add_annotation(x=x1, y=y, ax=x0, ay=y,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.5,
                arrowcolor="#4fc3f7", arrowwidth=2,
                text=label, font=dict(color="#90a4ae", size=9)
            )

        # Real data → Discriminator (vertical)
        fig.add_annotation(x=0.72, y=0.29, ax=0.50, ay=0.29,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.5,
            arrowcolor="#ef5350", arrowwidth=2,
            text="real", font=dict(color="#ef5350", size=9)
        )
        fig.add_annotation(x=0.72, y=0.56, ax=0.72, ay=0.29,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.5,
            arrowcolor="#ef5350", arrowwidth=2, text=""
        )

        # Feedback arrow D → G (curved via bottom)
        fig.add_annotation(x=0.28, y=0.56, ax=0.72, ay=0.56,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.5,
            arrowcolor="#ffb74d", arrowwidth=2,
            text="gradient (loss_G)", font=dict(color="#ffb74d", size=9)
        )

        # DP badge
        fig.add_shape(type="rect",
            x0=0.63, y0=0.84, x1=0.83, y1=0.96,
            fillcolor="#1a237e", line=dict(color="#ffb74d", width=1.5)
        )
        fig.add_annotation(x=0.73, y=0.90,
            text="🔐 DP-SGD: clip C=1.0 + noise σ",
            showarrow=False, font=dict(color="#ffb74d", size=9), align="center"
        )

        fig.update_layout(
            xaxis=dict(visible=False, range=[0, 1]),
            yaxis=dict(visible=False, range=[0, 1]),
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            height=450, margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.info("**Step 1 — D trains (DP-SGD):** Real + Fake → Loss → Clip gradients → Add noise → Update D")
        col2.info("**Step 2 — G trains (SGD):** Generate fake → Fool D → Loss → Update G")
        col3.info("**Step 3 — Privacy accounting:** RDP tracks ε after every batch across 300 epochs")

    # ── Tab 2: Generator ──────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Generator Architecture</div>', unsafe_allow_html=True)

        layers_g = [
            ("Input",          "Random Noise z",          "128 numbers",  "#1565c0", "N(0,I) — pure random"),
            ("Linear",         "Linear(128→256)",          "256 neurons",  "#1976d2", "Expand dimensions"),
            ("BatchNorm",      "BatchNorm(256)",            "256",          "#1e88e5", "Normalize activations"),
            ("LeakyReLU",      "LeakyReLU(0.2)",           "256",          "#42a5f5", "Non-linearity"),
            ("Dropout",        "Dropout(0.1)",              "256",          "#64b5f6", "10% neurons off"),
            ("Linear2",        "Linear(256→256)",           "256 neurons",  "#1976d2", "Deeper learning"),
            ("BN+Act+Drop",    "BN + LeakyReLU + Drop",    "256",          "#42a5f5", "Same block repeated"),
            ("Linear3",        "Linear(256→128)",           "128 neurons",  "#1e88e5", "Compress"),
            ("BN+Act2",        "BatchNorm + LeakyReLU",    "128",          "#64b5f6", ""),
            ("Output",         "Linear(128→12)",            "12 values",    "#0d47a1", "Synthetic patient record"),
        ]

        col1, col2 = st.columns([1, 2])
        with col1:
            for i, (key, name, size, color, note) in enumerate(layers_g):
                st.markdown(f"""
                <div style="background:{color};border-radius:8px;padding:8px 12px;
                margin:3px 0;text-align:center;">
                    <span style="color:white;font-weight:600;font-size:0.85rem">{name}</span>
                    <span style="color:#bbdefb;font-size:0.75rem;display:block">{size}</span>
                </div>
                {"<div style='text-align:center;color:#4fc3f7;font-size:1.2rem'>↓</div>" if i < len(layers_g)-1 else ""}
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("**Why each layer:**")
            explanations = {
                "Linear(128→256)": "Expand the 128-dim noise into a richer 256-dim representation. More neurons = more capacity to learn complex patterns.",
                "BatchNorm": "Normalizes layer outputs to zero mean and unit variance. Stabilizes training and speeds up convergence.",
                "LeakyReLU(0.2)": "Activation function. Unlike ReLU, passes 0.2x for negative values — prevents 'dying neurons' problem.",
                "Dropout(0.1)": "Randomly disables 10% of neurons during training. Prevents overfitting to training data.",
                "Linear(256→256)": "Second hidden layer — deeper network learns more abstract feature combinations.",
                "Linear(256→128)": "Compress back to 128 dimensions before final output.",
                "Linear(128→12)": "Final output layer — produces 12 values corresponding to the 11 features + target.",
            }
            for layer, exp in explanations.items():
                st.markdown(f"**{layer}:** {exp}")

    # ── Tab 3: Discriminator ──────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-header">Discriminator Architecture (DP-Compatible)</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 2])
        with col1:
            layers_d = [
                ("Input",      "Patient Record",          "12 features",  "#b71c1c", "Real or Fake"),
                ("Linear",     "Linear(12→256)",           "256 neurons",  "#c62828", "Expand"),
                ("LeakyReLU",  "LeakyReLU(0.2)",           "256",          "#e53935", "Activation"),
                ("Dropout",    "Dropout(0.3)",              "256",          "#ef5350", "30% off — regularize"),
                ("Linear2",    "Linear(256→256)",           "256 neurons",  "#c62828", "Deeper"),
                ("LReLU+Drop", "LeakyReLU + Dropout(0.3)", "256",          "#e53935", ""),
                ("Linear3",    "Linear(256→128)",           "128 neurons",  "#c62828", "Compress"),
                ("LeakyReLU3", "LeakyReLU(0.2)",           "128",          "#ef5350", ""),
                ("Output",     "Linear(128→1)",             "1 value",      "#7f0000", "Probability score"),
                ("Sigmoid",    "Sigmoid",                   "0.0 → 1.0",    "#4a0000", "Real=1, Fake=0"),
            ]
            for i, (key, name, size, color, note) in enumerate(layers_d):
                st.markdown(f"""
                <div style="background:{color};border-radius:8px;padding:8px 12px;
                margin:3px 0;text-align:center;">
                    <span style="color:white;font-weight:600;font-size:0.85rem">{name}</span>
                    <span style="color:#ffcdd2;font-size:0.75rem;display:block">{size}</span>
                </div>
                {"<div style='text-align:center;color:#f06292;font-size:1.2rem'>↓</div>" if i < len(layers_d)-1 else ""}
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("**Key Design Decisions:**")
            st.error("❌ No BatchNorm in Discriminator")
            st.markdown("""
            Opacus DP-SGD requires **per-sample gradient computation**.
            BatchNorm computes statistics across the entire batch — this is
            incompatible with per-sample gradients. Dropout is used instead
            for regularization.
            """)
            st.success("✅ Dropout(0.3) instead of BatchNorm")
            st.markdown("""
            30% dropout provides strong regularization without batch-level
            statistics. This keeps the Discriminator Opacus-compatible while
            maintaining training stability.
            """)
            st.info("""
            **DP-SGD Applied Here:**
            After loss.backward(), Opacus automatically:
            1. Clips each sample's gradient to norm ≤ C=1.0
            2. Adds Gaussian noise N(0, σ²C²I)
            3. Updates privacy accountant
            """)

            st.markdown("**Training Config:**")
            config = {
                "Optimizer": "Adam (β₁=0.5, β₂=0.999)",
                "Learning Rate": "2×10⁻⁴",
                "LR Scheduler": "StepLR (step=100, γ=0.5)",
                "Epochs": "300",
                "Batch Size": "512",
                "Gradient Clip C": "1.0",
                "Noise Levels σ": "0.5, 1.0, 2.0, 5.0",
                "Hardware": "RTX 4060 Laptop GPU 8GB",
            }
            for k, v in config.items():
                st.markdown(f"**{k}:** `{v}`")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 9 — FULL RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════
elif "Results" in page:
    st.markdown("# 📋 Complete Evaluation Results")
    st.divider()

    st.markdown(f"**TRTR Baseline (Train Real, Test Real):** Accuracy = {TRTR_ACC} | AUC = {TRTR_AUC}")
    st.caption("TRTR is the upper bound — a model trained on real data. Utility Ratio = TSTR / TRTR.")
    st.divider()

    display = RESULTS.drop(columns=["eps_num"]).copy()
    st.dataframe(
        display.style
        .background_gradient(subset=["Utility Ratio","Correlation"], cmap="Greens")
        .background_gradient(subset=["JSD","Wasserstein"], cmap="Reds_r")
        .background_gradient(subset=["MIA Acc"], cmap="RdYlGn_r")
        .format({
            "TSTR Acc":"{:.3f}", "TSTR AUC":"{:.3f}",
            "Utility Ratio":"{:.3f}", "JSD":"{:.3f}",
            "Wasserstein":"{:.3f}", "Correlation":"{:.3f}",
            "MIA Acc":"{:.3f}", "Leakage":"{:.3f}"
        }),
        use_container_width=True, hide_index=True, height=250
    )

    st.divider()
    st.markdown("**Metric Definitions**")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - **TSTR Acc** — Train Synthetic Test Real accuracy
        - **TSTR AUC** — Area under ROC curve (TSTR)
        - **Utility Ratio** — TSTR / TRTR (higher = better)
        - **JSD** — Jensen-Shannon Divergence (lower = better)
        """)
    with col2:
        st.markdown("""
        - **Wasserstein** — Earth mover distance (lower = better)
        - **Correlation** — Feature correlation preservation (higher = better)
        - **MIA Acc** — Membership Inference Attack accuracy (0.5 = perfect privacy)
        - **Leakage** — Privacy leakage score (0 = no leak, 1 = full leak)
        """)

    if os.path.exists("results/metrics/phase5_evaluation.csv"):
        st.divider()
        st.markdown("**Raw CSV Results**")
        raw = pd.read_csv("results/metrics/phase5_evaluation.csv")
        st.dataframe(raw, use_container_width=True, hide_index=True)
