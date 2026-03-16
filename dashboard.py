"""Luminary — GEO Share of Voice Dashboard"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Luminary — GEO Share of Voice",
    page_icon="🔆",
    layout="wide",
)

# ── Load data ────────────────────────────────────────────────────────────────

RESULTS_FILE = Path("data/analysis_results.json")
PRODUCT_FILE = Path("data/product_info.json")

if not RESULTS_FILE.exists():
    st.error("No analysis results found. Run `luminary analyze` first.")
    st.stop()

results = json.loads(RESULTS_FILE.read_text())
tracked_brand = ""
if PRODUCT_FILE.exists():
    pinfo = json.loads(PRODUCT_FILE.read_text())
    tracked_brand = pinfo.get("brand_name", "")

# ── Aggregate metrics ────────────────────────────────────────────────────────

SENT_MAP = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

brand_stats: dict[str, dict] = defaultdict(lambda: {
    "mentions": 0, "sentiments": [], "rec_strengths": [],
    "by_engine": defaultdict(int),
})
total_mentions = 0
engine_sample_counts: dict[str, int] = defaultdict(int)

for r in results:
    eng = r.get("engine", "unknown")
    engine_sample_counts[eng] += 1
    for bm in r.get("brands_mentioned", []):
        if not bm.get("mentioned", False):
            continue
        bname = bm["brand_name"]
        stats = brand_stats[bname]
        stats["mentions"] += 1
        total_mentions += 1
        stats["by_engine"][eng] += 1
        stats["sentiments"].append(SENT_MAP.get(bm.get("sentiment", "neutral"), 0.0))
        stats["rec_strengths"].append(bm.get("recommendation_strength", 3))

rows = []
for bname, stats in brand_stats.items():
    n = stats["mentions"]
    rows.append({
        "Brand": bname,
        "Share (%)": round((n / total_mentions * 100) if total_mentions else 0, 1),
        "Appear (%)": round((n / len(results) * 100) if results else 0, 1),
        "Avg Sentiment": round(sum(stats["sentiments"]) / len(stats["sentiments"]), 2) if stats["sentiments"] else 0,
        "Rec Strength": round(sum(stats["rec_strengths"]) / len(stats["rec_strengths"]), 1) if stats["rec_strengths"] else 0,
        "Mentions": n,
        "is_tracked": tracked_brand.lower() in bname.lower(),
        **{f"{eng}_mentions": stats["by_engine"].get(eng, 0) for eng in engine_sample_counts},
    })

df = pd.DataFrame(rows).sort_values("Share (%)", ascending=False).reset_index(drop=True)

# Citation stats
total_cit = 0
owned_cit = 0
engine_cit: dict[str, dict] = defaultdict(lambda: {"total": 0, "owned": 0})
for r in results:
    eng = r.get("engine", "unknown")
    for cit in r.get("citations", []):
        total_cit += 1
        engine_cit[eng]["total"] += 1
        if cit.get("is_owned"):
            owned_cit += 1
            engine_cit[eng]["owned"] += 1

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div style="text-align:center; padding: 1rem 0 0.5rem 0;">
    <h1 style="margin-bottom:0; color:#0ea5e9;">LUMINARY</h1>
    <p style="font-size:1.2rem; color:#94a3b8; margin-top:0;">GEO Share of Voice Dashboard</p>
</div>
""", unsafe_allow_html=True)

# ── KPI row ──────────────────────────────────────────────────────────────────

tracked_row = df[df["is_tracked"]].iloc[0] if df["is_tracked"].any() else None
rank = int(df[df["is_tracked"]].index[0]) + 1 if df["is_tracked"].any() else None

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Tracked Brand", tracked_brand or "—")
with col2:
    st.metric("SOV Rank", f"#{rank}" if rank else "—", f"out of {len(df)}")
with col3:
    st.metric("Share of Voice", f"{tracked_row['Share (%)']:.1f}%" if tracked_row is not None else "—")
with col4:
    avg_comp_sent = df[~df["is_tracked"]]["Avg Sentiment"].mean()
    sent_val = tracked_row["Avg Sentiment"] if tracked_row is not None else 0
    st.metric("Avg Sentiment", f"{sent_val:+.2f}", f"{sent_val - avg_comp_sent:+.2f} vs competitors")
with col5:
    st.metric("Citations Owned", f"{owned_cit}/{total_cit}", f"{owned_cit/total_cit*100:.0f}%" if total_cit else "0%")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# 1. SHARE OF VOICE
# ══════════════════════════════════════════════════════════════════════════════

st.subheader("1. Share of Voice Rankings")

left, right = st.columns([3, 2])

with left:
    top_n = st.slider("Show top N brands", 5, 30, 15, key="sov_slider")
    df_top = df.head(top_n).copy()

    colors = ["#0ea5e9" if tracked_brand.lower() in b.lower() else "#475569" for b in df_top["Brand"]]

    fig = px.bar(
        df_top,
        x="Share (%)",
        y="Brand",
        orientation="h",
        text="Share (%)",
    )
    fig.update_traces(
        marker_color=colors,
        texttemplate="%{text:.1f}%",
        textposition="outside",
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        height=max(400, top_n * 32),
        margin=dict(l=0, r=40, t=10, b=10),
        xaxis_title="Share of Voice (%)",
        yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.dataframe(
        df_top[["Brand", "Share (%)", "Appear (%)", "Avg Sentiment", "Rec Strength", "Mentions"]],
        hide_index=True,
        height=max(400, top_n * 32),
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# 2. ENGINE BREAKDOWN
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("2. Engine Breakdown")

engine_cols = [c for c in df.columns if c.endswith("_mentions")]
engines = [c.replace("_mentions", "") for c in engine_cols]

df_eng = df.head(10)[["Brand"] + engine_cols].copy()
for col, eng in zip(engine_cols, engines):
    total = engine_sample_counts.get(eng, 1)
    df_eng[eng] = (df_eng[col] / total * 100).round(1)

df_eng_melted = df_eng[["Brand"] + engines].melt(id_vars="Brand", var_name="Engine", value_name="Appear (%)")

fig2 = px.bar(
    df_eng_melted,
    x="Brand",
    y="Appear (%)",
    color="Engine",
    barmode="group",
    color_discrete_map={
        "claude": "#d97706",
        "perplexity": "#0ea5e9",
        "chatgpt": "#10b981",
    },
)
fig2.update_layout(
    height=400,
    margin=dict(l=0, r=0, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 3. SENTIMENT vs RECOMMENDATION
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("3. Sentiment vs Recommendation Strength")

df_scatter = df.head(20).copy()
df_scatter["color"] = df_scatter["is_tracked"].map({True: "Tracked Brand", False: "Competitor"})

fig3 = px.scatter(
    df_scatter,
    x="Avg Sentiment",
    y="Rec Strength",
    size="Mentions",
    color="color",
    text="Brand",
    color_discrete_map={"Tracked Brand": "#0ea5e9", "Competitor": "#64748b"},
    size_max=50,
)
fig3.update_traces(textposition="top center", textfont_size=11)
fig3.update_layout(
    height=500,
    margin=dict(l=0, r=0, t=10, b=10),
    xaxis_title="Average Sentiment (-1 to +1)",
    yaxis_title="Recommendation Strength (1-5)",
    showlegend=True,
)

# Add quadrant lines at competitor averages
avg_sent = df_scatter[~df_scatter["is_tracked"]]["Avg Sentiment"].mean()
avg_rec = df_scatter[~df_scatter["is_tracked"]]["Rec Strength"].mean()
fig3.add_hline(y=avg_rec, line_dash="dash", line_color="#94a3b8", opacity=0.5, annotation_text="Avg Rec")
fig3.add_vline(x=avg_sent, line_dash="dash", line_color="#94a3b8", opacity=0.5, annotation_text="Avg Sent")

st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 4. HEAD-TO-HEAD COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("4. Head-to-Head Comparison")

brand_list = df["Brand"].tolist()
default_b1 = brand_list.index(tracked_brand) if tracked_brand in brand_list else 0
competitors_list = [b for b in brand_list if tracked_brand.lower() not in b.lower()]

col_a, col_b = st.columns(2)
with col_a:
    b1 = st.selectbox("Brand 1", brand_list, index=default_b1)
with col_b:
    b2 = st.selectbox("Brand 2", competitors_list, index=0)

r1 = df[df["Brand"] == b1].iloc[0]
r2 = df[df["Brand"] == b2].iloc[0]

metrics = ["Share (%)", "Appear (%)", "Avg Sentiment", "Rec Strength"]
fig4 = go.Figure()

fig4.add_trace(go.Bar(name=b1, x=metrics, y=[r1[m] for m in metrics], marker_color="#0ea5e9"))
fig4.add_trace(go.Bar(name=b2, x=metrics, y=[r2[m] for m in metrics], marker_color="#64748b"))
fig4.update_layout(
    barmode="group",
    height=350,
    margin=dict(l=0, r=0, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig4, use_container_width=True)

# Delta table
delta_data = []
for m in metrics:
    v1, v2 = r1[m], r2[m]
    delta_data.append({"Metric": m, b1: v1, b2: v2, "Delta": round(v1 - v2, 2)})
st.dataframe(pd.DataFrame(delta_data), hide_index=True, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 5. AUTO-DISCOVERED COMPETITORS
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("5. Auto-Discovered Competitors")

df_comp = df[~df["is_tracked"]][["Brand", "Mentions", "Avg Sentiment", "Rec Strength"]].head(25).copy()
st.dataframe(df_comp, hide_index=True, use_container_width=True, height=400)

# ══════════════════════════════════════════════════════════════════════════════
# 6. CITATION TRACKING
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("6. Citation Tracking")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Total Citations", total_cit)
with c2:
    st.metric("Owned Citations", owned_cit)
with c3:
    st.metric("Owned Rate", f"{owned_cit/total_cit*100:.1f}%" if total_cit else "0%")

if engine_cit:
    cit_df = pd.DataFrame([
        {"Engine": eng, "Total": v["total"], "Owned": v["owned"],
         "Owned Rate (%)": round(v["owned"]/v["total"]*100, 1) if v["total"] else 0}
        for eng, v in engine_cit.items()
    ])
    st.dataframe(cit_df, hide_index=True, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 7. KEY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("7. Key Insights")

if tracked_row is not None:
    insights = []

    # Rank
    insights.append(f"**{tracked_brand}** ranks **#{rank}** out of {len(df)} brands mentioned by AI engines.")

    # Sentiment
    sent_diff = tracked_row["Avg Sentiment"] - avg_comp_sent
    if sent_diff < -0.2:
        insights.append(f"⚠️ **Sentiment gap:** {tracked_brand} ({tracked_row['Avg Sentiment']:+.2f}) trails the competitor average ({avg_comp_sent:+.2f}) by {abs(sent_diff):.2f} points. AI engines mention the brand but don't describe it as favorably as competitors.")
    elif sent_diff > 0.2:
        insights.append(f"✅ **Sentiment lead:** {tracked_brand} ({tracked_row['Avg Sentiment']:+.2f}) outperforms the competitor average ({avg_comp_sent:+.2f}).")

    # Recommendation
    avg_comp_rec = df[~df["is_tracked"]]["Rec Strength"].mean()
    rec_diff = tracked_row["Rec Strength"] - avg_comp_rec
    if rec_diff < -0.3:
        insights.append(f"⚠️ **Recommendation gap:** {tracked_brand} ({tracked_row['Rec Strength']:.1f}/5) is recommended less strongly than competitors ({avg_comp_rec:.1f}/5).")

    # Citations
    if owned_cit == 0 and total_cit > 0:
        insights.append(f"⚠️ **Citation gap:** {total_cit} total citations found but none point to the brand's website. The brand's content is not being used as a source by AI engines.")

    # Top competitor
    top_comp = df[~df["is_tracked"]].iloc[0]
    insights.append(f"🏆 **Top competitor:** {top_comp['Brand']} ({top_comp['Share (%)']:.1f}% SOV, {top_comp['Avg Sentiment']:+.2f} sentiment, {top_comp['Rec Strength']:.1f}/5 rec)")

    for insight in insights:
        st.markdown(insight)

# ── Footer ───────────────────────────────────────────────────────────────────

st.divider()
st.caption(f"Luminary v0.1.0 · {len(results)} responses analyzed · Engines: {', '.join(engine_sample_counts.keys())}")
