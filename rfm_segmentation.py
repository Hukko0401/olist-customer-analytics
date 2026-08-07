import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="RFM Segmentation",
    page_icon="",
    layout="wide"
)

MOTHERDUCK_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJlbWFpbCI6InRodXRuYTIzNDE2QHN0LnVlbC5lZHUudm4iLCJtZFJlZ2lvbiI6ImF3cy11cy1lYXN0LTEiLCJzZXNzaW9uIjoidGh1dG5hMjM0MTYuc3QudWVsLmVkdS52biIsInBhdCI6IlV3d1RMdkxNeHltLTllaGE3Z1haemFaTmtwVUItcDB5dTRmQ0NmT2VwbWciLCJ1c2VySWQiOiI1MDJjY2RkYy1lMTc4LTRiNDUtOGQ3ZC0xNDUxOTIwMGNiMzYiLCJpc3MiOiJtZF9wYXQiLCJyZWFkT25seSI6ZmFsc2UsInRva2VuVHlwZSI6InJlYWRfd3JpdGUiLCJpYXQiOjE3Nzk4MTkwMjN9.WXtHQvRAnASSe-13Qd1ccgJ6jmyMOvEU6SlSySrhwpU"
GOLD   = "olist_dw.gold_main_gold"
SILVER = "olist_dw.silver"

@st.cache_resource
def get_con():
    return duckdb.connect(f"md:olist_dw?motherduck_token={MOTHERDUCK_TOKEN}")

con = get_con()

@st.cache_data(ttl=600)
def load_rfm_raw():
    df = con.execute(f"""
        SELECT
            c.customer_unique_id,
            MAX(c.customer_state)                 AS customer_state,
            COUNT(DISTINCT fo.order_id)            AS frequency,
            MAX(fo.order_purchase_timestamp)       AS last_order_date,
            ROUND(SUM(fo.total_order_value), 2)    AS monetary
        FROM {GOLD}.fact_orders fo
        JOIN {SILVER}.customers c ON fo.customer_id = c.customer_id
        WHERE fo.order_status = 'delivered'
        GROUP BY c.customer_unique_id
    """).df()

    snapshot_date = df["last_order_date"].max()
    df["recency"] = (snapshot_date - df["last_order_date"]).dt.days
    df = df.drop(columns=["last_order_date"])
    return df

# ── Load ─────────────────────────────────────────────────────
st.title("RFM Customer Segmentation")
st.caption("Segment customers by Recency – Frequency – Monetary to help managers identify VIP customers, at-risk customers, and optimize marketing strategies for each group.")

with st.spinner("Loading data..."):
    df = load_rfm_raw().copy()

# ── RFM Scoring ──────────────────────────────────────────────
df["R_score"] = pd.qcut(df["recency"].rank(method="first"),
                         5, labels=[5,4,3,2,1]).astype(int)
df["F_score"] = pd.qcut(df["frequency"].rank(method="first"),
                         5, labels=[1,2,3,4,5]).astype(int)
df["M_score"] = pd.qcut(df["monetary"].rank(method="first"),
                         5, labels=[1,2,3,4,5]).astype(int)
df["RFM_score"] = df["R_score"] + df["F_score"] + df["M_score"]

# ── KMeans cố định K=6 ───────────────────────────────────────
K = 6
X = StandardScaler().fit_transform(df[["recency","frequency","monetary"]])
df["cluster"] = KMeans(n_clusters=K, random_state=42, n_init=10).fit_predict(X)

cluster_profile = (
    df.groupby("cluster")
      .agg(
          Avg_Recency   =("recency",            "mean"),
          Avg_Frequency =("frequency",          "mean"),
          Avg_Monetary  =("monetary",           "mean"),
          Customers     =("customer_unique_id", "count")
      )
      .round(2)
      .reset_index()
)

# ── Segment Mapping cố định ───────────────────────────────────
label_map = {
    5: "New",         # Recency thấp nhất
    4: "Champions",   # Monetary cao nhất
    2: "Loyal",       # Frequency cao nhất
    0: "Returning",   # Giá trị khá, quay lại mua
    1: "At Risk",     # Giá trị thấp, bắt đầu giảm tương tác
    3: "Lost"         # Recency cao nhất
}

df["segment"] = df["cluster"].map(label_map)
cluster_profile["Segment"] = cluster_profile["cluster"].map(label_map)
cluster_profile = cluster_profile[
    ["cluster","Segment","Avg_Recency","Avg_Frequency","Avg_Monetary","Customers"]
]

SEGMENT_ORDER = ["Champions","Loyal","Returning","New","At Risk","Lost"]

# ── Cluster Profile ───────────────────────────────────────────
st.subheader("Cluster Profile")
st.dataframe(cluster_profile, use_container_width=True, hide_index=True)

# ── KPI ──────────────────────────────────────────────────────
seg_counts = (
    df["segment"].value_counts()
      .reindex(SEGMENT_ORDER)
      .dropna()
)

st.metric("Total Customers", f"{len(df):,}")

cols = st.columns(len(seg_counts))
for i, (seg, cnt) in enumerate(seg_counts.items()):
    cols[i].metric(seg, f"{cnt:,}", f"{cnt/len(df)*100:.1f}%")

st.divider()

# ── Charts ───────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Distribution by Segment")
    fig = px.pie(df, names="segment", hole=0.4,
                 category_orders={"segment": SEGMENT_ORDER},
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Monetary vs Recency")
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig = px.scatter(sample, x="recency", y="monetary",
                     color="segment", size="frequency", opacity=0.7,
                     category_orders={"segment": SEGMENT_ORDER},
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     labels={"recency":"Recency (days)","monetary":"Monetary (R$)"})
    fig.update_xaxes(autorange="reversed")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

# ── Segment Characteristics ───────────────────────────────────
st.subheader("Segment Characteristics")
summary = (
    df.groupby("segment")
      .agg(
          Customers     =("customer_unique_id", "count"),
          Avg_Recency   =("recency",   "mean"),
          Avg_Frequency =("frequency", "mean"),
          Avg_Monetary  =("monetary",  "mean"),
          Total_Revenue =("monetary",  "sum")
      )
      .round(1)
      .reset_index()
)
summary["segment"] = pd.Categorical(summary["segment"],
                                     categories=SEGMENT_ORDER, ordered=True)
summary = summary.sort_values("segment")
summary["Total_Revenue"] = summary["Total_Revenue"].apply(lambda x: f"R${x:,.0f}")
st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Revenue Contribution by Segment ──────────────────────────
st.subheader("Revenue Contribution by Segment")
st.caption("Which customer segment generates the most revenue?")

revenue_seg = (
    df.groupby("segment")["monetary"].sum()
      .reset_index()
)
revenue_seg["segment"] = pd.Categorical(revenue_seg["segment"],
                                         categories=SEGMENT_ORDER, ordered=True)
revenue_seg = revenue_seg.sort_values("segment")
revenue_seg["pct"] = (revenue_seg["monetary"] / revenue_seg["monetary"].sum() * 100).round(1)

col1, col2 = st.columns(2)
with col1:
    fig = px.bar(revenue_seg, x="segment", y="monetary",
                 color="segment", text="pct",
                 category_orders={"segment": SEGMENT_ORDER},
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=380, showlegend=False,
                      xaxis_title="Segment", yaxis_title="Total Revenue (R$)")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.pie(revenue_seg, names="segment", values="monetary",
                 category_orders={"segment": SEGMENT_ORDER},
                 color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4)
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

# ── RFM Score Distribution ────────────────────────────────────
st.subheader("RFM Score Distribution by Segment")
fig = px.box(df, x="segment", y="RFM_score",
             color="segment",
             category_orders={"segment": SEGMENT_ORDER},
             color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(height=380, showlegend=False,
                  xaxis_title="Segment", yaxis_title="RFM Score")
st.plotly_chart(fig, use_container_width=True)

# ── Marketing Action Recommendations ─────────────────────────
st.subheader("Marketing Action Recommendations")
actions = {
    "Champions": "Offer VIP perks, exclusive rewards, and premium loyalty benefits",
    "Loyal": "Retain with loyalty points, personalized offers, and membership programs",
    "Returning": "Recommend related products and encourage repeat purchases",
    "New": "Provide onboarding campaigns and incentives for a second purchase",
    "At Risk": "Send win-back campaigns, discounts, and re-engagement emails",
    "Lost": "Run final reactivation campaigns or exclude from active marketing lists"
}
for seg in SEGMENT_ORDER:
    if seg in seg_counts.index:
        st.info(f"**{seg}** — {actions[seg]}")

# ── Export ───────────────────────────────────────────────────
st.divider()
st.subheader("Export Results")
export_df = df[["customer_unique_id","customer_state",
                "recency","frequency","monetary",
                "R_score","F_score","M_score","RFM_score","segment"]]
csv = export_df.to_csv(index=False).encode("utf-8")
st.download_button("Download RFM Results (.csv)",
                   data=csv, file_name="rfm_segments.csv", mime="text/csv")