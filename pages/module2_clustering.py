import streamlit as st

# ── Access Control ─────────────────────────────────────────────────────
if not st.session_state.get("logged_in", False):
    st.warning("🔒 Please login first from the Home page.")
    st.stop()
if st.session_state.get("role") != "admin":
    st.error("🔒 Access Denied — This module is for Admin/Teacher only.")
    st.info("👈 Please go to Module 3 or Module 4 from the sidebar.")
    st.stop()

import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans, AgglomerativeClustering
from pathlib import Path

st.set_page_config(page_title="Module 2 — Clustering", layout="wide")

# ── Load Dataset ───────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.parent.resolve()
DATASET_PATH = SCRIPT_DIR / "study_behavior_dataset.csv"

if not DATASET_PATH.exists():
    st.warning("⚠️ Dataset not found. Please place `study_behavior_dataset.csv` in the StudyTrack folder.")
    st.stop()

df = pd.read_csv(str(DATASET_PATH))
df.columns = df.columns.str.strip()

# -----------------------------
# Encode Columns
# -----------------------------
pattern_map = {
    "Consistent": 0,
    "Last Minute": 1,
    "Irregular": 2,
    "Morning": 0,
    "Afternoon": 1,
    "Evening": 2,
    "Night": 3
}

df["StudyPattern_Encoded"] = df["Study_Pattern"].map(pattern_map)

distraction_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

df["Distraction_Encoded"] = df["Distraction_Level"].map(distraction_map)

# Handle missing values
df = df.fillna(0)

# -----------------------------
# Train Clustering Models
# -----------------------------

# Effort behaviour
kmeans_effort = KMeans(n_clusters=3, random_state=42, n_init=10)
df["effort_cluster"] = kmeans_effort.fit_predict(
    df[["Study_Time_Hours", "Attention_Span_Minutes"]]
)

# Performance
kmeans_perf = KMeans(n_clusters=3, random_state=42, n_init=10)
df["performance_cluster"] = kmeans_perf.fit_predict(
    df[["Past_Score_Percentage", "Quiz_Score_Percentage"]]
)

# Study Pattern
kmeans_pattern = KMeans(n_clusters=3, random_state=42, n_init=10)
df["pattern_cluster"] = kmeans_pattern.fit_predict(
    df[["StudyPattern_Encoded", "Study_Time_Hours"]]
)

# Distraction impact using Agglomerative Clustering
agg_distraction = AgglomerativeClustering(n_clusters=3)
df["distraction_cluster"] = agg_distraction.fit_predict(
    df[["Distraction_Encoded", "Study_Time_Hours"]]
)

# Effort vs Performance
agg = AgglomerativeClustering(n_clusters=3)
df["effort_perf_cluster"] = agg.fit_predict(
    df[["Study_Time_Hours", "Quiz_Score_Percentage"]]
)

# -----------------------------
# Streamlit Title
# -----------------------------
st.title("📊 Student Behaviour Clustering Dashboard")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Student Input")

study_time = st.sidebar.slider("Study Time (hours)", 0, 10, 3)
attention_span = st.sidebar.slider("Attention Span (minutes)", 0, 120, 30)

past_score = st.sidebar.slider("Past Score (%)", 0, 100, 60)
quiz_score = st.sidebar.slider("Quiz Score (%)", 0, 100, 65)

distraction_level = st.sidebar.selectbox(
    "Distraction Level",
    ["Low", "Medium", "High"]
)

study_pattern = st.sidebar.selectbox(
    "Study Pattern",
    ["Morning", "Afternoon", "Evening", "Night",
     "Consistent", "Last Minute", "Irregular"]
)

pattern_encoded     = pattern_map.get(study_pattern, 0)
distraction_encoded = distraction_map[distraction_level]

# -----------------------------
# Predict Clusters
# -----------------------------
effort_cluster      = kmeans_effort.predict([[study_time, attention_span]])[0]
performance_cluster = kmeans_perf.predict([[past_score, quiz_score]])[0]
pattern_cluster     = kmeans_pattern.predict([[pattern_encoded, study_time]])[0]

# -----------------------------
# Effort Behaviour Plot
# -----------------------------
st.subheader("Effort Behaviour Clusters")

fig1 = px.scatter(df, x="Study_Time_Hours", y="Attention_Span_Minutes",
                  color=df["effort_cluster"].astype(str))
fig1.add_scatter(x=[study_time], y=[attention_span], mode="markers",
                 marker=dict(size=15, color="red"), name="Student Input")
st.plotly_chart(fig1, use_container_width=True)

# -----------------------------
# Performance Plot
# -----------------------------
st.subheader("Performance Clusters")

fig2 = px.scatter(df, x="Past_Score_Percentage", y="Quiz_Score_Percentage",
                  color=df["performance_cluster"].astype(str))
fig2.add_scatter(x=[past_score], y=[quiz_score], mode="markers",
                 marker=dict(size=15, color="red"), name="Student Input")
st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# Study Pattern Plot
# -----------------------------
st.subheader("Study Pattern Clusters")

fig3 = px.scatter(df, x="StudyPattern_Encoded", y="Study_Time_Hours",
                  color=df["pattern_cluster"].astype(str))
fig3.add_scatter(x=[pattern_encoded], y=[study_time], mode="markers",
                 marker=dict(size=15, color="red"), name="Student Input")
st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# Distraction Impact Plot
# -----------------------------
st.subheader("Distraction Impact")

fig4 = px.scatter(df, x="Distraction_Encoded", y="Study_Time_Hours",
                  color=df["distraction_cluster"].astype(str))
fig4.add_scatter(x=[distraction_encoded], y=[study_time], mode="markers",
                 marker=dict(size=15, color="red"), name="Student Input")
st.plotly_chart(fig4, use_container_width=True)

# -----------------------------
# Effort vs Performance
# -----------------------------
st.subheader("Effort vs Performance")

fig5 = px.scatter(df, x="Study_Time_Hours", y="Quiz_Score_Percentage",
                  color=df["effort_perf_cluster"].astype(str))
fig5.add_scatter(x=[study_time], y=[quiz_score], mode="markers",
                 marker=dict(size=15, color="red"), name="Student Input")
st.plotly_chart(fig5, use_container_width=True)

# -----------------------------
# Display Predicted Clusters
# -----------------------------
st.subheader("Predicted Student Clusters")

st.success(f"Effort Behaviour Cluster: {effort_cluster}")
st.success(f"Performance Cluster: {performance_cluster}")
st.success(f"Study Pattern Cluster: {pattern_cluster}")

st.subheader("Student Behaviour Insight")

# Effort Behaviour
if effort_cluster == 0:
    st.info("📘 Moderate Effort Student: You study occasionally but consistency can improve.")
elif effort_cluster == 1:
    st.success("🎯 Focused Learner: Good study time and attention span.")
else:
    st.warning("⚠️ Low Study Effort: Increasing study time and focus could improve results.")

# Performance Behaviour
if performance_cluster == 0:
    st.info("📊 Average Performer: Your scores are stable but there is room for improvement.")
elif performance_cluster == 1:
    st.success("🏆 High Performer: Excellent academic performance.")
else:
    st.warning("📉 Struggling Performer: Consider revising study strategies.")

# Study Pattern Behaviour
if pattern_cluster == 0:
    st.info("📅 Consistent Study Pattern: Regular studying helps retention.")
elif pattern_cluster == 1:
    st.warning("⏳ Last Minute Studier: Try spreading study sessions across days.")
else:
    st.info("🔄 Irregular Study Pattern: Building a routine may improve learning.")
