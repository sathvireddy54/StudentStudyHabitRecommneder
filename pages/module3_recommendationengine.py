import streamlit as st

# ── Access Control ─────────────────────────────────────────────────────
if not st.session_state.get("logged_in", False):
    st.warning("🔒 Please login first from the Home page.")
    st.stop()

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import datetime

st.set_page_config(page_title="AI Study Habit Recommender", layout="wide")

st.title("📚 AI-Based Student Study Habit Recommender")

# ── Load full dataset if available, else use sample ───────────────────
SCRIPT_DIR   = Path(__file__).parent.parent.resolve()
DATASET_PATH = SCRIPT_DIR / "study_behavior_dataset.csv"

if DATASET_PATH.exists():
    df_full = pd.read_csv(str(DATASET_PATH))
    df_full.columns = df_full.columns.str.strip()
    df = pd.DataFrame({
        "Student_ID":    df_full["Student_ID"] if "Student_ID" in df_full.columns
                         else range(1, len(df_full) + 1),
        "Study_Hours":   df_full["Study_Time_Hours"],
        "Attention_Span":df_full["Attention_Span_Minutes"],
        "Quiz_Score":    df_full["Quiz_Score_Percentage"],
        "Distraction":   df_full["Distraction_Level"].map(
                             {"Low": 0, "Medium": 1, "High": 2}).fillna(1),
    })
else:
    # ---------------------------
    # SAMPLE DATASET
    # ---------------------------
    data = {
        "Student_ID":    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "Study_Hours":   [2, 3, 5, 6, 4, 7, 8, 3, 2, 6],
        "Attention_Span":[20, 30, 45, 60, 35, 70, 80, 25, 20, 55],
        "Quiz_Score":    [40, 50, 65, 75, 55, 85, 90, 45, 35, 70],
        "Distraction":   [2, 1, 0, 0, 1, 0, 0, 2, 2, 1]
    }
    df = pd.DataFrame(data)

df = df.fillna(0)

features = df[["Study_Hours", "Attention_Span", "Quiz_Score", "Distraction"]]

scaler = StandardScaler()
X = scaler.fit_transform(features)

model = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X)

# ---------------------------
# SIDEBAR : STUDENT ID
# ---------------------------
st.sidebar.header("Select Student")

student_id = st.sidebar.selectbox("Student ID", df["Student_ID"].tolist())

student = df[df["Student_ID"] == student_id].iloc[0]

study_hours = student["Study_Hours"]
attention   = student["Attention_Span"]
score       = student["Quiz_Score"]
distraction = student["Distraction"]
cluster     = student["Cluster"]

# ---------------------------
# CLUSTER RECOMMENDATIONS
# ---------------------------
def recommendation(cluster):
    if cluster == 0:
        return "Morning 7AM - 9AM", "45 minutes", "10 min break", "+15%"
    elif cluster == 1:
        return "Afternoon 2PM - 5PM", "30 minutes", "5 min break", "+12%"
    elif cluster == 2:
        return "Evening 6PM - 9PM", "60 minutes", "15 min break", "+20%"
    else:
        return "Night 9PM - 11PM", "40 minutes", "10 min break", "+10%"

time_slot, duration, breaks, effect = recommendation(cluster)

# ---------------------------
# CLUSTER TYPE & TOOL
# ---------------------------
st.subheader("🧠 Learning Behavior Analysis")

if cluster == 0:
    cluster_type = "Distracted Learner"
    tool         = "Site Blocker"
    strategy     = "Block distracting websites during study sessions"
elif cluster == 1:
    cluster_type = "Visual Learner"
    tool         = "Digital Notes / Mind Maps"
    strategy     = "Use diagrams, visual notes, and color-coded learning"
elif cluster == 2:
    cluster_type = "Low Focus Learner"
    tool         = "Pomodoro Timer"
    strategy     = "Use short focused sessions with frequent breaks"
else:
    cluster_type = "High Focus Learner"
    tool         = "Mock Test Platforms"
    strategy     = "Practice mock tests and timed exams"

col1, col2, col3 = st.columns(3)
col1.metric("Cluster Type",     cluster_type)
col2.metric("Recommended Tool", tool)
col3.metric("Study Strategy",   strategy)

# ---------------------------
# OPTIMAL STUDY SLOT
# ---------------------------
st.subheader("⏰ Optimal Study Time Slot")
st.info(time_slot)

# ---------------------------
# EXPECTED PERFORMANCE
# ---------------------------
st.subheader("📈 Expected Performance Improvement")

weeks  = ["Week1", "Week2", "Week3", "Week4"]
scores = [score, score + 3, score + 6, score + 10]

fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(weeks, scores, marker='o')
ax.set_xlabel("Weeks")
ax.set_ylabel("Score")
st.pyplot(fig)
plt.close(fig)

# ---------------------------
# WEEKLY SCHEDULE
# ---------------------------
st.subheader("🗓 Weekly Study Schedule")

days  = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
hours = [
    study_hours,
    study_hours,
    max(study_hours - 1, 1),
    max(study_hours - 1, 1),
    study_hours + 1,
    study_hours + 2,
    study_hours + 2
]

schedule = pd.DataFrame({"Day": days, "Hours": hours})

fig2, ax2 = plt.subplots(figsize=(4, 3))
ax2.bar(schedule["Day"], schedule["Hours"])
ax2.set_ylabel("Study Hours")
st.pyplot(fig2)
plt.close(fig2)

# ---------------------------
# EXAM COUNTDOWN
# ---------------------------
st.subheader("📅 Exam Countdown Planner")

exam_date = st.date_input("Select Exam Date")
if exam_date:
    days_left = (exam_date - datetime.date.today()).days
    st.metric("Days Remaining", days_left)

# ---------------------------
# ADAPTIVE RECOMMENDATION
# ---------------------------
st.subheader("🔄 Adaptive Recommendation")

feedback = st.selectbox("How was today's study session?", ["Good", "Average", "Poor"])

if feedback == "Good":
    st.success("Increase difficulty level")
elif feedback == "Average":
    st.info("Maintain current schedule")
else:
    st.warning("Reduce distractions and take more breaks")

# ---------------------------
# POMODORO TIMER
# ---------------------------
st.subheader("🍅 Pomodoro Timer")

minutes = st.slider("Focus Minutes", 15, 60, 25)

if st.button("Start Pomodoro"):
    st.success(f"Focus for {minutes} minutes!")
    st.info("Take 5 min break after session")

# ---------------------------
# FOCUS MUSIC
# ---------------------------
st.subheader("🎵 Focus Music")

music = st.selectbox("Select Music Type",
                     ["Lo-fi Beats", "Instrumental", "Classical", "White Noise"])
st.write("Recommended:", music, "Playlist")

# ---------------------------
# SITE BLOCKER
# ---------------------------
st.subheader("🚫 Site Blocker")

sites = st.multiselect("Block Sites",
                       ["Instagram", "YouTube", "Facebook", "Gaming"])
notes = st.text_area("Notes")

if st.button("Save Notes"):
    st.success("Notes saved")

# ---------------------------
# PRODUCTIVITY SCORE
# ---------------------------
st.subheader("📊 Productivity Score")

productivity = (study_hours * 5) + (attention * 0.2) - (distraction * 10)
st.metric("Your Productivity Score", round(productivity, 2))

# ---------------------------
# STUDY STREAK
# ---------------------------
st.subheader("🔥 Study Streak")

streak = st.slider("Days studied continuously", 0, 30, 5)
st.write("Current Streak:", streak, "days")

if streak > 7:
    st.success("Great consistency!")
