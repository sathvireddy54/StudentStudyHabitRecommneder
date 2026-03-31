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
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Module 1 — EDA & Preprocessing", layout="wide")

st.title("📊 Module 1: Data Preprocessing & EDA")
st.markdown("---")

# ── Load Dataset ───────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.parent.resolve()
DATASET_PATH = SCRIPT_DIR / "study_behavior_dataset.csv"

@st.cache_data
def load_data():
    if DATASET_PATH.exists():
        df = pd.read_csv(str(DATASET_PATH))
        df.columns = df.columns.str.strip()
        return df
    return None

df = load_data()

if df is None:
    st.warning("⚠️ Dataset not found. Please place `study_behavior_dataset.csv` in the StudyTrack folder.")
    st.stop()

# ── Basic Info ─────────────────────────────────────────────────────────
st.subheader("Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

st.subheader("Dataset Shape")
st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

st.subheader("Column Names")
st.write(df.columns.tolist())

st.subheader("Dataset Info")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records",  df.shape[0])
col2.metric("Total Columns",  df.shape[1])
col3.metric("Missing Values", int(df.isnull().sum().sum()))
col4.metric("Duplicate Rows", int(df.duplicated().sum()))

st.subheader("Statistical Summary")
st.dataframe(df.describe(), use_container_width=True)

st.subheader("Missing Values per Column")
st.dataframe(df.isnull().sum().reset_index().rename(
    columns={"index": "Column", 0: "Missing Count"}), use_container_width=True)

st.subheader("Duplicate Rows")
st.write(df.duplicated().sum())

df = df.drop_duplicates()

st.markdown("---")

# ── Distribution Plots ─────────────────────────────────────────────────
st.subheader("Distribution of Study Time (Hours)")
fig, ax = plt.subplots()
ax.hist(df['Study_Time_Hours'], bins=10)
ax.set_title("Distribution of Study Time (Hours)")
ax.set_xlabel("Study Time (Hours)")
ax.set_ylabel("Frequency")
st.pyplot(fig)
plt.close(fig)

st.subheader("Distribution of Attention Span (Minutes)")
fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(df['Attention_Span_Minutes'], bins=12)
ax.set_title("Distribution of Attention Span (Minutes)")
ax.set_xlabel("Attention Span (Minutes)")
ax.set_ylabel("Frequency")
st.pyplot(fig)
plt.close(fig)

st.subheader("Study Pattern Distribution (Bar)")
fig, ax = plt.subplots(figsize=(6, 4))
df['Study_Pattern'].value_counts().plot(kind='bar', ax=ax)
ax.set_title("Study Pattern Distribution")
ax.set_xlabel("Study Pattern")
ax.set_ylabel("Number of Students")
st.pyplot(fig)
plt.close(fig)

st.markdown("---")

# ── Relationship Analysis ──────────────────────────────────────────────
st.subheader("Past Score vs Quiz Score")
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(df['Past_Score_Percentage'], df['Quiz_Score_Percentage'], alpha=0.7)
ax.set_title("Past Score vs Quiz Score")
ax.set_xlabel("Past Score (%)")
ax.set_ylabel("Quiz Score (%)")
st.pyplot(fig)
plt.close(fig)

st.subheader("Distraction Level vs Quiz Score")
fig, ax = plt.subplots(figsize=(6, 5))
df.boxplot(column='Quiz_Score_Percentage', by='Distraction_Level', ax=ax)
ax.set_title("Distraction Level vs Quiz Score")
plt.suptitle("")
ax.set_xlabel("Distraction Level")
ax.set_ylabel("Quiz Score (%)")
st.pyplot(fig)
plt.close(fig)

st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', ax=ax)
ax.set_title("Correlation Heatmap")
st.pyplot(fig)
plt.close(fig)

# ── Pie Chart ─────────────────────────────────────────────────────────
st.subheader("Study Pattern Distribution (Pie)")
study_counts = df['Study_Pattern'].value_counts()
fig, ax = plt.subplots(figsize=(6, 6))
ax.pie(study_counts, labels=study_counts.index,
       autopct='%1.1f%%', startangle=90)
ax.set_title("Study Pattern Distribution")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown("---")

# ── 4-in-1 Dashboard ──────────────────────────────────────────────────
st.subheader("Study Habit Analysis Dashboard")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

sns.scatterplot(x='Past_Score_Percentage', y='Quiz_Score_Percentage',
                data=df, ax=axes[0, 0])
axes[0, 0].set_title("Past Score vs Quiz Score")
axes[0, 0].set_xlabel("Past Score (%)")
axes[0, 0].set_ylabel("Quiz Score (%)")

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm',
            linewidths=0.5, ax=axes[0, 1])
axes[0, 1].set_title("Correlation Heatmap")

sns.boxplot(x='Distraction_Level', y='Quiz_Score_Percentage',
            data=df, ax=axes[1, 0])
axes[1, 0].set_title("Distraction Level vs Quiz Score")
axes[1, 0].set_xlabel("Distraction Level")
axes[1, 0].set_ylabel("Quiz Score (%)")

study_counts = df['Study_Pattern'].value_counts()
axes[1, 1].pie(study_counts, labels=study_counts.index,
               autopct='%1.1f%%', startangle=90,
               wedgeprops={'edgecolor': 'black'})
axes[1, 1].set_title("Study Pattern Distribution")

plt.suptitle("Study Habit Analysis Dashboard", fontsize=18)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
