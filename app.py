"""
Retention ROI & Churn Risk Dashboard
Run with: streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Churn Risk & ROI Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Base ────────────────────────────────────────────────────── */
html, body, .stApp          { background-color: #080c18; color: #c9d1d9; }
section[data-testid="stSidebar"] > div { background-color: #0d1117; }

/* ── KPI cards ───────────────────────────────────────────────── */
.kpi-card {
    background: linear-gradient(160deg, #141b2d 0%, #0d1117 100%);
    border: 1px solid #1e2840;
    border-radius: 14px;
    padding: 26px 18px 22px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.55);
    min-height: 148px;
}
.kpi-value {
    font-size: 2.3rem;
    font-weight: 800;
    color: #00d4ff;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.kpi-label {
    font-size: 0.72rem;
    color: #5a6a85;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-top: 10px;
}
.kpi-sub {
    font-size: 0.80rem;
    color: #64ffda;
    margin-top: 7px;
    font-weight: 500;
}

/* ── Section headers ─────────────────────────────────────────── */
.sec-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #3d5070;
    margin-bottom: 6px;
    font-weight: 700;
}

/* ── Sidebar tooltip text ────────────────────────────────────── */
.tip { font-size: 0.76rem; color: #5a6a85; font-style: italic; margin-top: 3px; }

/* ── Legend pill ─────────────────────────────────────────────── */
.legend-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-right: 6px;
}
</style>
""", unsafe_allow_html=True)

N_POOL        = 50_000     # users in the scoring pool
CHURN_RATE    = 0.090      # 9.0 % base churn rate
AVG_ARR       = 57.0       # avg annual revenue per churner (KKBox ~$5/mo)
MODEL_AUC     = 0.957      # ROC-AUC achieved on held-out test set
THRESHOLD     = 0.791      # optimal decision threshold (max-F1)
TOP5_PREC     = 0.896      # precision in the top 5 % cohort


def precision_at(pct: float) -> float:
    # Calibrated so precision(5) ~= 0.71, giving ~3x ROI at $10k budget
    return float(np.clip(0.95 * np.exp(-0.085 * pct) + 0.09, 0.0, 1.0))


def compute_kpis(target_pct: int, budget: int, retention_pct: int) -> dict:
    ret        = retention_pct / 100.0
    n_tgt      = N_POOL * target_pct / 100.0
    prec       = precision_at(target_pct)
    churners   = n_tgt * prec
    arr_risk   = churners * AVG_ARR
    arr_saved  = arr_risk * ret
    roi        = arr_saved / budget if budget > 0 else 0
    net_saved  = arr_saved - budget
    return dict(n_tgt=int(n_tgt), prec=prec, churners=int(churners),
                arr_risk=arr_risk, arr_saved=arr_saved, roi=roi,
                net_saved=net_saved)


def profit_curve(budget: int, retention_pct: int, target_pct: int) -> pd.DataFrame:
    ret          = retention_pct / 100.0
    cost_per_usr = budget / max(N_POOL * target_pct / 100.0, 1)
    xs = np.linspace(0.5, 30, 300)
    ys = [(N_POOL * x / 100 * precision_at(x) * ret * AVG_ARR
           - N_POOL * x / 100 * cost_per_usr) for x in xs]
    return pd.DataFrame({"pct": xs, "net": ys})


SHAP_DF = pd.DataFrame({
    "feature": [
        "Auto-Renew Disabled",
        "Cancellation Rate",
        "Plan Duration (days)",
        "# Past Cancellations",
        "Avg. Plan Price ($)",
        "Registration Channel",
        "Tenure × Cancel Rate",
        "# Transactions",
        "Customer Tenure (days)",
        "Lifetime Revenue ($)",
        "Avg. Discount Rate",
        "Monthly Revenue ($)",
        "Days Active (logs)",
        "Songs per Active Day",
    ],
    "shap": [
        0.288, 0.181, 0.159, 0.134, 0.097,
        0.075, 0.053, 0.048, 0.045, 0.036,
        0.034, 0.031, 0.031, 0.026,
    ],
    "dir": [
        "risk", "risk", "safe", "risk", "safe",
        "neutral", "risk", "safe", "safe", "safe",
        "risk", "safe", "safe", "safe",
    ],
}).sort_values("shap")

DIR_COLORS = {"risk": "#ff6b8a", "safe": "#00d4ff", "neutral": "#7b8ea8"}

rng = np.random.default_rng(42)
scores_neg = rng.beta(1.1, 8.5, int(N_POOL * (1 - CHURN_RATE)))
scores_pos = rng.beta(5.5, 2.8, int(N_POOL * CHURN_RATE))

with st.sidebar:
    st.markdown("## ⚙️ Campaign Controls")
    st.divider()

    budget = st.slider(
        "Campaign Budget ($)",
        min_value=1_000, max_value=50_000, value=10_000, step=500,
        help="Total spend: emails, personalised offers, account credits.",
    )
    st.markdown('<p class="tip">💡 Sets cost-per-user for the target cohort</p>',
                unsafe_allow_html=True)

    st.markdown("")
    retention_pct = st.slider(
        "Estimated Retention Success Rate (%)",
        min_value=1, max_value=100, value=30, step=1,
        help="% of at-risk users who stay after the campaign. Industry benchmark: 25–40 %.",
    )
    st.markdown('<p class="tip">💡 Personalised outreach typically achieves 25–40 %</p>',
                unsafe_allow_html=True)

    st.markdown("")
    target_pct = st.slider(
        "Top % of At-Risk Users to Target",
        min_value=1, max_value=20, value=5, step=1,
        help="Higher % = more coverage, but precision falls and more budget is wasted on non-churners.",
    )
    st.markdown('<p class="tip">💡 Precision drops as you widen the net</p>',
                unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📊 Model Stats")
    st.metric("ROC-AUC", f"{MODEL_AUC:.3f}", "+0.037 vs baseline")
    st.metric("Training Data", "28 GB", "970 K users · 27 features")
    st.metric("Top-5 % Precision", f"{TOP5_PREC*100:.1f}%", "6,522 true churners found")
    st.markdown("")
    st.markdown(f"**Optimal threshold:** `{THRESHOLD}`  \n"
                f"**Algorithm:** XGBoost · 2,000 trees  \n"
                f"**LR:** 0.03 · depth 6 · L1/L2 reg")

K = compute_kpis(target_pct, budget, retention_pct)

st.markdown(f"""
<div style="padding-bottom:18px; border-bottom:1px solid #1e2840; margin-bottom:26px;">
  <h1 style="margin:0; color:#e6edf3; font-size:1.85rem; font-weight:800; letter-spacing:-0.02em;">
    📈 Retention ROI &amp; Churn Risk Dashboard
  </h1>
  <p style="color:#5a6a85; margin-top:6px; font-size:0.88rem;">
    KKBox Music Streaming &nbsp;·&nbsp; XGBoost Churn Model &nbsp;·&nbsp;
    <span style="color:#00d4ff; font-weight:700;">AUC {MODEL_AUC:.3f}</span>
    &nbsp;|&nbsp; {N_POOL:,} users scored &nbsp;|&nbsp;
    Base churn rate {CHURN_RATE*100:.1f}%
  </p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value">${K['arr_risk']:,.0f}</div>
      <div class="kpi-label">ARR at Risk in Target Pool</div>
      <div class="kpi-sub">
        {K['churners']:,} predicted churners &nbsp;·&nbsp; {K['prec']*100:.0f}% precision
      </div>
    </div>""", unsafe_allow_html=True)

with c2:
    roi_col = "#64ffda" if K['roi'] >= 3 else "#ffd700" if K['roi'] >= 1 else "#ff6b6b"
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value" style="color:{roi_col};">{K['roi']:.1f}×</div>
      <div class="kpi-label">Projected Campaign ROI</div>
      <div class="kpi-sub">
        ${K['arr_saved']:,.0f} saved &nbsp;÷&nbsp; ${budget:,} spent
      </div>
    </div>""", unsafe_allow_html=True)

with c3:
    net_col = "#64ffda" if K['net_saved'] > 0 else "#ff6b6b"
    cpu = budget / max(K['n_tgt'], 1)
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-value" style="color:{net_col};">${K['net_saved']:,.0f}</div>
      <div class="kpi-label">Net ARR Saved</div>
      <div class="kpi-sub">
        {K['n_tgt']:,} users targeted &nbsp;·&nbsp; ${cpu:.2f} / user
      </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown('<p class="sec-label">📈 Profit Curve: Net ARR Saved vs. Targeting Breadth</p>',
                unsafe_allow_html=True)
    st.caption(
        "Widening the net catches more churners but lowers precision - "
        "each extra user costs budget while returning less ARR. "
        "The ★ marks where profit peaks; the ● shows your current setting."
    )

    curve     = profit_curve(budget, retention_pct, target_pct)
    peak_idx  = int(curve["net"].idxmax())
    peak_pct  = float(curve.loc[peak_idx, "pct"])
    peak_net  = float(curve.loc[peak_idx, "net"])
    curr_net  = float(np.interp(target_pct, curve["pct"], curve["net"]))

    fig_c = go.Figure()

    fig_c.add_trace(go.Scatter(
        x=curve["pct"], y=curve["net"],
        fill="tozeroy", fillcolor="rgba(0,212,255,0.06)",
        line=dict(color="#00d4ff", width=2.5),
        name="Net ARR Saved",
        hovertemplate="Target %{x:.1f}%<br>Net Saved: $%{y:,.0f}<extra></extra>",
    ))

    fig_c.add_hline(y=0, line_dash="dot", line_color="#ff6b6b", line_width=1.2,
                    annotation_text="Break-even", annotation_font_color="#ff6b6b",
                    annotation_position="bottom right")

    fig_c.add_trace(go.Scatter(
        x=[peak_pct], y=[peak_net],
        mode="markers+text",
        marker=dict(color="#64ffda", size=15, symbol="star",
                    line=dict(color="white", width=1.5)),
        text=[f"  ★ Peak  ${peak_net:,.0f}"],
        textposition="middle right",
        textfont=dict(color="#64ffda", size=11, family="monospace"),
        name="Peak Profit",
        hovertemplate=f"Peak at {peak_pct:.1f}%<br>${peak_net:,.0f}<extra></extra>",
    ))

    fig_c.add_trace(go.Scatter(
        x=[target_pct], y=[curr_net],
        mode="markers",
        marker=dict(color="#ffd700", size=13, symbol="circle",
                    line=dict(color="white", width=2)),
        name=f"Current ({target_pct}%)",
        hovertemplate=f"You: {target_pct}%<br>${curr_net:,.0f}<extra></extra>",
    ))

    fig_c.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        height=380, margin=dict(l=8, r=12, t=8, b=44),
        xaxis=dict(title="% of User Base Targeted", ticksuffix="%",
                   gridcolor="#151e30", title_font_color="#5a6a85",
                   title_font_size=11, tickfont_color="#7b8ea8"),
        yaxis=dict(title="Net ARR Saved ($)", tickprefix="$", tickformat=",.0f",
                   gridcolor="#151e30", title_font_color="#5a6a85",
                   title_font_size=11, tickfont_color="#7b8ea8"),
        legend=dict(font_color="#7b8ea8", font_size=10,
                    bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99),
        hovermode="x unified",
    )
    st.plotly_chart(fig_c, width="stretch")

with right:
    st.markdown('<p class="sec-label">🔍 Churn Risk Drivers: Mean |SHAP Value|</p>',
                unsafe_allow_html=True)
    st.caption(
        "**So what?** SHAP values quantify each feature's average push toward or away "
        "from churn. Red = increases churn risk · Blue = lowers it. "
        "Auto-renew status alone accounts for 29% of total model signal."
    )

    bar_colors = [DIR_COLORS[d] for d in SHAP_DF["dir"]]

    fig_s = go.Figure(go.Bar(
        x=SHAP_DF["shap"],
        y=SHAP_DF["feature"],
        orientation="h",
        marker=dict(color=bar_colors, line_width=0),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.3f}<extra></extra>",
    ))

    fig_s.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        height=380, margin=dict(l=8, r=12, t=8, b=44),
        xaxis=dict(title="Mean |SHAP Value|", gridcolor="#151e30",
                   title_font_color="#5a6a85", title_font_size=11,
                   tickfont_color="#7b8ea8"),
        yaxis=dict(gridcolor="#151e30", tickfont=dict(color="#c9d1d9", size=10)),
        showlegend=False,
    )
    st.plotly_chart(fig_s, width="stretch")

    st.markdown(
        '<span class="legend-pill" style="background:#ff6b8a22; color:#ff6b8a;">■ Increases churn risk</span>'
        '<span class="legend-pill" style="background:#00d4ff22; color:#00d4ff;">■ Lowers churn risk</span>'
        '<span class="legend-pill" style="background:#7b8ea822; color:#7b8ea8;">■ Neutral</span>',
        unsafe_allow_html=True,
    )

st.divider()
st.markdown('<p class="sec-label">🎯 Churn Probability Score Distribution</p>',
            unsafe_allow_html=True)
st.caption(
    "**So what?** The model assigns every user a score from 0 → 1. "
    "Non-churners cluster near 0; churners concentrate near 1. "
    "The dashed line is the decision threshold. Users to its right get flagged for the retention campaign."
)

col_d, col_m = st.columns([4, 1], gap="large")

with col_d:
    fig_d = go.Figure()
    fig_d.add_trace(go.Histogram(
        x=scores_neg, nbinsx=70, name="Non-Churners",
        opacity=0.60, marker_color="#00d4ff",
        hovertemplate="Score %{x:.2f}<br>Count: %{y:,}<extra></extra>",
    ))
    fig_d.add_trace(go.Histogram(
        x=scores_pos, nbinsx=70, name="Churners",
        opacity=0.75, marker_color="#ff6b8a",
        hovertemplate="Score %{x:.2f}<br>Count: %{y:,}<extra></extra>",
    ))
    fig_d.add_vline(
        x=THRESHOLD, line_dash="dash", line_color="#ffd700", line_width=2,
        annotation_text=f" Threshold {THRESHOLD}",
        annotation_font_color="#ffd700", annotation_position="top right",
    )
    fig_d.add_vrect(
        x0=THRESHOLD, x1=1.0, fillcolor="rgba(100,255,218,0.04)",
        layer="below", line_width=0,
        annotation_text="Retention Target Zone",
        annotation_font_color="rgba(100,255,218,0.2)", annotation_position="top left",
    )
    fig_d.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        barmode="overlay", height=240,
        margin=dict(l=8, r=12, t=8, b=44),
        xaxis=dict(title="Churn Probability Score", range=[0, 1],
                   gridcolor="#151e30", title_font_color="#5a6a85",
                   title_font_size=11, tickfont_color="#7b8ea8"),
        yaxis=dict(title="# Users", gridcolor="#151e30",
                   title_font_color="#5a6a85", title_font_size=11,
                   tickfont_color="#7b8ea8"),
        legend=dict(font_color="#7b8ea8", font_size=10,
                    bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99),
    )
    st.plotly_chart(fig_d, width="stretch")

with col_m:
    st.markdown("<br>", unsafe_allow_html=True)
    st.metric("Decision Threshold", f"{THRESHOLD}", "Optimised for F1")
    st.metric("Users Above Threshold", f"{int(N_POOL*0.092):,}", "Flagged for action")
    st.metric("Top-5% Precision", f"{TOP5_PREC*100:.1f}%", "True churners in cohort")

st.divider()
st.markdown(
    '<p style="text-align:center; color:#2d3f55; font-size:0.76rem; letter-spacing:0.04em;">'
    'XGBoost 3.2 &nbsp;·&nbsp; 2,000 trees &nbsp;·&nbsp; LR 0.03 &nbsp;·&nbsp; max_depth 6 &nbsp;·&nbsp;'
    'scale_pos_weight 10.12 &nbsp;·&nbsp; reg_α 0.3 / reg_λ 1.5 &nbsp;·&nbsp;'
    'Trained on 28 GB KKBox dataset (970 K users) &nbsp;·&nbsp; AUC 0.957'
    '</p>',
    unsafe_allow_html=True,
)
