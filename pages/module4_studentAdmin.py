import streamlit as st

# ── Access Control ─────────────────────────────────────────────────────
if not st.session_state.get("logged_in", False):
    st.warning("🔒 Please login first from the Home page.")
    st.stop()

import pandas as pd
import datetime
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Always save retrain_meta.json next to this script, regardless of working directory
SCRIPT_DIR        = Path(__file__).parent.parent.resolve()
RETRAIN_META_PATH = SCRIPT_DIR / "retrain_meta.json"
LOG_PATH          = SCRIPT_DIR / "study_logs.csv"

st.set_page_config(page_title="StudyTrack - Student UI + Admin Panel", layout="wide")

# ============================================================
# Navigation
# ============================================================
# Show Admin Panel option only to admin role
if st.session_state.get("role") == "admin":
    page = st.sidebar.radio("Navigate", ["Student Interface", "Admin Panel"])
else:
    page = st.sidebar.radio("Navigate", ["Student Interface"])
    st.sidebar.info("🔒 Admin Panel is accessible to teachers only.")

# ============================================================
# Default Dataset
# ============================================================
@st.cache_data
def load_default_data():
    return pd.DataFrame({
        "Student_ID":            [1,    2,        3,       4,      5      ],
        "Study_Time_Hours":      [2,    3,        5,       6,      4      ],
        "Attention_Span_Minutes":[20,   30,       45,      60,     35     ],
        "Past_Score_Percentage": [35,   45,       55,      65,     50     ],
        "Quiz_Score_Percentage": [40,   50,       65,      75,     55     ],
        "Distraction_Level":     ["High","Medium","Low",   "Low",  "Medium"],
        "Study_Pattern":         ["Morning","Afternoon","Evening","Night","Morning"],
        "Subject":               ["General","General","General","General","General"]
    })

if "df" not in st.session_state:
    st.session_state.df = load_default_data()


# ============================================================
# MODULE 2 — Multi-Cluster Training
# Replicates all 5 clustering models from module2.txt exactly
# ============================================================
def run_module2_clustering(data):
    data = data.copy()

    pattern_map     = {"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3,
                       "Consistent": 0, "Last Minute": 1, "Irregular": 2}
    distraction_map = {"Low": 0, "Medium": 1, "High": 2}

    data["StudyPattern_Encoded"]  = data["Study_Pattern"].map(pattern_map).fillna(0)
    data["Distraction_Encoded"]   = data["Distraction_Level"].map(distraction_map).fillna(1)
    data = data.fillna(0)

    n   = len(data)
    n_k = min(3, n)

    models = {}

    # 1. Effort behaviour — KMeans (Module 2)
    kmeans_effort = KMeans(n_clusters=n_k, random_state=42, n_init=10)
    data["effort_cluster"] = kmeans_effort.fit_predict(
        data[["Study_Time_Hours", "Attention_Span_Minutes"]]
    )
    models["kmeans_effort"] = kmeans_effort

    # 2. Performance — KMeans (Module 2)
    kmeans_perf = KMeans(n_clusters=n_k, random_state=42, n_init=10)
    data["performance_cluster"] = kmeans_perf.fit_predict(
        data[["Past_Score_Percentage", "Quiz_Score_Percentage"]]
    )
    models["kmeans_perf"] = kmeans_perf

    # 3. Study pattern — KMeans (Module 2)
    kmeans_pattern = KMeans(n_clusters=n_k, random_state=42, n_init=10)
    data["pattern_cluster"] = kmeans_pattern.fit_predict(
        data[["StudyPattern_Encoded", "Study_Time_Hours"]]
    )
    models["kmeans_pattern"] = kmeans_pattern

    # 4. Distraction impact — AgglomerativeClustering (Module 2)
    if n_k >= 2:
        agg_dist = AgglomerativeClustering(n_clusters=n_k)
        data["distraction_cluster"] = agg_dist.fit_predict(
            data[["Distraction_Encoded", "Study_Time_Hours"]]
        )
        models["agg_distraction"] = agg_dist
    else:
        data["distraction_cluster"] = 0
        models["agg_distraction"] = None

    # 5. Effort vs Performance — AgglomerativeClustering (Module 2)
    if n_k >= 2:
        agg_ep = AgglomerativeClustering(n_clusters=n_k)
        data["effort_perf_cluster"] = agg_ep.fit_predict(
            data[["Study_Time_Hours", "Quiz_Score_Percentage"]]
        )
        models["agg_effort_perf"] = agg_ep
    else:
        data["effort_perf_cluster"] = 0
        models["agg_effort_perf"] = None

    # Silhouette score — average across all 5 cluster models for a combined accuracy
    sil_scores = []

    # 1. Effort cluster
    if n_k >= 2 and len(set(data["effort_cluster"])) >= 2:
        sil_scores.append(silhouette_score(
            data[["Study_Time_Hours", "Attention_Span_Minutes"]],
            data["effort_cluster"]
        ))

    # 2. Performance cluster
    if n_k >= 2 and len(set(data["performance_cluster"])) >= 2:
        sil_scores.append(silhouette_score(
            data[["Past_Score_Percentage", "Quiz_Score_Percentage"]],
            data["performance_cluster"]
        ))

    # 3. Pattern cluster
    if n_k >= 2 and len(set(data["pattern_cluster"])) >= 2:
        sil_scores.append(silhouette_score(
            data[["StudyPattern_Encoded", "Study_Time_Hours"]],
            data["pattern_cluster"]
        ))

    # 4. Distraction cluster
    if n_k >= 2 and len(set(data["distraction_cluster"])) >= 2:
        sil_scores.append(silhouette_score(
            data[["Distraction_Encoded", "Study_Time_Hours"]],
            data["distraction_cluster"]
        ))

    # 5. Effort vs Performance cluster
    if n_k >= 2 and len(set(data["effort_perf_cluster"])) >= 2:
        sil_scores.append(silhouette_score(
            data[["Study_Time_Hours", "Quiz_Score_Percentage"]],
            data["effort_perf_cluster"]
        ))

    # Convert silhouette score (range -1 to 1) to percentage (0–100%)
    # Formula: ((score + 1) / 2) * 100 maps -1→0%, 0→50%, 1→100%
    raw_score = sum(sil_scores) / len(sil_scores) if sil_scores else 0.0
    score = round(((raw_score + 1) / 2) * 100, 1)

    return data, models, score


# ============================================================
# MODULE 3 — Recommendation Engine
# Replicates all logic from module3.txt
# ============================================================
def run_module3_recommendation(student, effort_cluster, performance_cluster, pattern_cluster):

    # Cluster type, tool, strategy (Module 3: Learning Behavior Analysis)
    cluster_profiles = {
        0: {"type": "Distracted Learner",
            "tool": "Site Blocker",
            "strategy": "Block distracting websites during study sessions"},
        1: {"type": "Visual Learner",
            "tool": "Digital Notes / Mind Maps",
            "strategy": "Use diagrams, visual notes, and colour-coded learning"},
        2: {"type": "Low Focus Learner",
            "tool": "Pomodoro Timer",
            "strategy": "Use short focused sessions with frequent breaks"},
        3: {"type": "High Focus Learner",
            "tool": "Mock Test Platforms",
            "strategy": "Practice mock tests and timed exams"},
    }
    profile = cluster_profiles.get(int(effort_cluster) % 4, cluster_profiles[0])

    # Optimal time slot (Module 3: recommendation())
    def recommendation(c):
        c = int(c) % 4
        slots = {
            0: ("Morning 7AM – 9AM",   "45 minutes", "10 min break", "+15%"),
            1: ("Afternoon 2PM – 5PM", "30 minutes", "5 min break",  "+12%"),
            2: ("Evening 6PM – 9PM",   "60 minutes", "15 min break", "+20%"),
            3: ("Night 9PM – 11PM",    "40 minutes", "10 min break", "+10%"),
        }
        return slots[c]

    time_slot, duration, breaks, effect = recommendation(effort_cluster)

    # Effort behaviour insight (Module 2 labels shown in Module 3)
    ec = int(effort_cluster) % 3
    effort_insight = [
        ("📘 Moderate Effort Student", "You study occasionally but consistency can improve."),
        ("🎯 Focused Learner",          "Good study time and attention span."),
        ("⚠️ Low Study Effort",         "Increasing study time and focus could improve results."),
    ][ec]

    # Performance insight
    pc = int(performance_cluster) % 3
    perf_insight = [
        ("📊 Average Performer",    "Your scores are stable but there is room for improvement."),
        ("🏆 High Performer",       "Excellent academic performance."),
        ("📉 Struggling Performer", "Consider revising study strategies."),
    ][pc]

    # Study pattern insight
    pa = int(pattern_cluster) % 3
    pattern_insight = [
        ("📅 Consistent Study Pattern", "Regular studying helps retention."),
        ("⏳ Last Minute Studier",       "Try spreading study sessions across days."),
        ("🔄 Irregular Study Pattern",   "Building a routine may improve learning."),
    ][pa]

    # Score projection (Module 3)
    base = float(student["Quiz_Score_Percentage"])
    projected = [base, base + 3, base + 6, base + 10]

    # Productivity score (Module 3 formula)
    dist_map = {"Low": 0, "Medium": 1, "High": 2}
    dist_val = dist_map.get(str(student["Distraction_Level"]), 1)
    productivity = (
        float(student["Study_Time_Hours"]) * 5
        + float(student["Attention_Span_Minutes"]) * 0.2
        - dist_val * 10
    )

    return {
        "profile":         profile,
        "time_slot":       time_slot,
        "duration":        duration,
        "breaks":          breaks,
        "effect":          effect,
        "effort_insight":  effort_insight,
        "perf_insight":    perf_insight,
        "pattern_insight": pattern_insight,
        "projected":       projected,
        "productivity":    round(productivity, 2),
    }


# ============================================================
# Helper: retrain everything and update session state
# ============================================================
def retrain_all(data):
    data, models, score = run_module2_clustering(data)
    st.session_state.df             = data
    st.session_state.models         = models
    st.session_state.model_accuracy = score
    # last_retrain_time is NOT set here —
    # only set when user clicks Quick Retrain or Full Retrain


def load_study_logs():
    """Load saved student logs from CSV — only entries from Save Log button."""
    if LOG_PATH.exists():
        logs = pd.read_csv(str(LOG_PATH))
        logs.columns = logs.columns.str.strip()
        return logs
    return pd.DataFrame(columns=[
        "Student_ID", "Date", "Study_Time_Hours", "Attention_Span_Minutes",
        "Study_Pattern", "Distraction_Level", "Past_Score_Percentage",
        "Quiz_Score_Percentage", "Subject"
    ])


# ============================================================
# Persist retrain metadata to disk so it survives app restarts
# ============================================================
def save_retrain_meta():
    meta = {
        "last_retrain_time": st.session_state.last_retrain_time.strftime("%Y-%m-%d %H:%M:%S")
                             if st.session_state.last_retrain_time else None,
        "retrain_log":       st.session_state.retrain_log,
        "retrain_count":     st.session_state.retrain_count,
    }
    with open(str(RETRAIN_META_PATH), "w") as f:
        json.dump(meta, f)

def load_retrain_meta():
    if RETRAIN_META_PATH.exists():
        with open(str(RETRAIN_META_PATH), "r") as f:
            meta = json.load(f)
        last = meta.get("last_retrain_time")
        return (
            datetime.datetime.strptime(last, "%Y-%m-%d %H:%M:%S") if last else None,
            meta.get("retrain_log", []),
            meta.get("retrain_count", 0),
        )
    return None, [], 0


# ============================================================
# Boot: first-time initialisation
# ============================================================
if "models" not in st.session_state:
    retrain_all(st.session_state.df)

# Load persisted retrain metadata on first boot
if "last_retrain_time" not in st.session_state:
    last_rt, retrain_log, retrain_count = load_retrain_meta()
    st.session_state.last_retrain_time = last_rt
    st.session_state.retrain_log       = retrain_log
    st.session_state.retrain_count     = retrain_count

for key, default in [
    ("model_accuracy", 0.0),
    ("uploaded_df",    None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# Load study logs from CSV into session state
if "study_logs" not in st.session_state:
    st.session_state.study_logs = load_study_logs()


# ============================================================
# STUDENT INTERFACE
# ============================================================
if page == "Student Interface":
    st.title("📒 Study Behavior Tracker")

    all_ids     = st.session_state.df["Student_ID"].tolist()
    selected_id = st.sidebar.selectbox("View Student", all_ids, index=len(all_ids) - 1)

    # ── Log Study Session ──────────────────────────────────
    st.subheader("Log Study Session")
    date         = st.date_input("Date", datetime.date.today())
    duration_min = st.number_input("Study Duration (minutes)", 0, 300, 90)
    study_time   = st.selectbox("Study Time", ["Morning", "Afternoon", "Evening", "Night"])
    subject      = st.text_input("Subject", "Mathematics")
    distractions = st.selectbox("Distractions", ["Low", "Medium", "High"])
    past_score   = st.slider("Past Score (%)", 0, 100, 55)
    quiz_score   = st.slider("Quiz Score (%)", 0, 100, 60)

    if st.button("Save Log"):
        new_log = {
            "Student_ID":             selected_id,          # use selected student, not a new one
            "Study_Time_Hours":       round(duration_min / 60, 2),
            "Attention_Span_Minutes": min(duration_min, 120),
            "Study_Pattern":          study_time,
            "Distraction_Level":      distractions,
            "Past_Score_Percentage":  past_score,
            "Quiz_Score_Percentage":  quiz_score,
            "Subject":                subject,
            "Date":                   str(date),
        }

        # Update the main df row for this student with latest values
        for col, val in new_log.items():
            if col in st.session_state.df.columns:
                st.session_state.df.loc[
                    st.session_state.df["Student_ID"] == selected_id, col
                ] = val
        retrain_all(st.session_state.df)

        # Append to study_logs CSV — this is the source for performance charts
        new_log_df = pd.DataFrame([new_log])
        if LOG_PATH.exists():
            existing   = pd.read_csv(str(LOG_PATH))
            new_log_df = pd.concat([existing, new_log_df], ignore_index=True)
        new_log_df.to_csv(str(LOG_PATH), index=False)
        st.session_state.study_logs = new_log_df
        st.success(f"✅ Log saved for Student {selected_id}!")

    # ── Load selected student ──────────────────────────────
    student_row = st.session_state.df[st.session_state.df["Student_ID"] == selected_id]
    if student_row.empty:
        st.warning("Student not found.")
        st.stop()
    student = student_row.iloc[0]

    effort_cluster      = int(student.get("effort_cluster",      0))
    performance_cluster = int(student.get("performance_cluster", 0))
    pattern_cluster     = int(student.get("pattern_cluster",     0))
    distraction_cluster = int(student.get("distraction_cluster", 0))
    effort_perf_cluster = int(student.get("effort_perf_cluster", 0))

    # ── Module 3: Recommendation ───────────────────────────
    rec = run_module3_recommendation(
        student, effort_cluster, performance_cluster, pattern_cluster
    )

    # ── Learning Behavior Analysis ─────────────────────────
    st.subheader("🧠 Learning Behavior Analysis")
    col1, col2, col3 = st.columns(3)
    col1.metric("Cluster Type",     rec["profile"]["type"])
    col2.metric("Recommended Tool", rec["profile"]["tool"])
    col3.metric("Study Strategy",   rec["profile"]["strategy"])

    # ── Optimal Study Slot ─────────────────────────────────
    st.subheader("⏰ Optimal Study Time Slot")
    c1, c2, c3, c4 = st.columns(4)
    c1.info(f"🕐 {rec['time_slot']}")
    c2.info(f"⏱ Duration: {rec['duration']}")
    c3.info(f"☕ Break: {rec['breaks']}")
    c4.info(f"📈 Effect: {rec['effect']}")

    # ── Productivity Score ─────────────────────────────────
    st.subheader("📊 Productivity Score")
    st.metric("Your Productivity Score", rec["productivity"])

    # ── Performance Progress ───────────────────────────────
    st.subheader("📈 Performance Progress")

    # Get only LOGGED sessions for this student from study_logs CSV
    # Reload from CSV each render so graphs update immediately after Save Log
    fresh_logs = load_study_logs()
    student_logs = fresh_logs[
        fresh_logs["Student_ID"] == selected_id
    ].reset_index(drop=True) if len(fresh_logs) > 0 else pd.DataFrame()

    past_val    = float(student["Past_Score_Percentage"])
    quiz_val    = float(student["Quiz_Score_Percentage"])
    improvement = quiz_val - past_val

    col_p1, col_p2, col_p3 = st.columns(3)
    col_p1.metric("Past Score",  f"{past_val:.0f}%")
    col_p2.metric("Quiz Score",  f"{quiz_val:.0f}%")
    col_p3.metric("Improvement", f"{improvement:+.2f}%")

    if len(student_logs) >= 2:
        # Show real score progression from logged sessions
        fig_prog, ax_prog = plt.subplots(figsize=(5, 3))
        session_labels = [f"Session {i+1}" for i in range(len(student_logs))]
        ax_prog.plot(session_labels,
                     student_logs["Quiz_Score_Percentage"].tolist(),
                     marker='o', linewidth=2, color="steelblue")
        ax_prog.fill_between(range(len(student_logs)),
                             student_logs["Quiz_Score_Percentage"].tolist(),
                             alpha=0.15, color="steelblue")
        ax_prog.set_ylim(0, 100)
        ax_prog.set_ylabel("Quiz Score (%)")
        ax_prog.set_title(f"Score Progress — Student {int(selected_id)}")
        plt.xticks(rotation=15, fontsize=8)
        st.pyplot(fig_prog)
        plt.close(fig_prog)
    else:
        # Only 1 or no logged session — show simple past → current chart
        fig_prog, ax_prog = plt.subplots(figsize=(5, 3))
        ax_prog.plot(["Past Score", "Current Quiz Score"], [past_val, quiz_val],
                     marker='o', linewidth=2, color="steelblue")
        ax_prog.fill_between(["Past Score", "Current Quiz Score"], [past_val, quiz_val],
                             alpha=0.15, color="steelblue")
        ax_prog.set_ylim(0, 100)
        ax_prog.set_ylabel("Score (%)")
        ax_prog.set_title(f"Score Progress — Student {int(student['Student_ID'])}")
        st.pyplot(fig_prog)
        plt.close(fig_prog)
        st.caption("ℹ️ Log more sessions to see real score progression.")

    # ── Weekly Performance ─────────────────────────────────
    st.subheader("📊 Weekly Performance")

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sh   = float(student["Study_Time_Hours"])

    if len(student_logs) >= 2:
        # Real logged data — take last 7 sessions
        recent = student_logs.tail(7).reset_index(drop=True)
        session_labels = [f"S{i+1}" for i in range(len(recent))]
        weekly_hours   = recent["Study_Time_Hours"].tolist()
        weekly_scores  = recent["Quiz_Score_Percentage"].tolist()

        fig_weekly, ax_weekly = plt.subplots(figsize=(6, 3))
        ax_twin = ax_weekly.twinx()
        ax_weekly.bar(session_labels, weekly_hours, color="steelblue",
                      alpha=0.6, label="Study Hours")
        ax_twin.plot(session_labels, weekly_scores, marker='o', color="tomato",
                     linewidth=2, label="Quiz Score (%)")
        ax_weekly.set_ylabel("Study Hours", color="steelblue")
        ax_twin.set_ylabel("Quiz Score (%)", color="tomato")
        ax_weekly.set_title(f"Session Performance — Student {int(selected_id)}")
        ax_weekly.tick_params(axis='y', labelcolor="steelblue")
        ax_twin.tick_params(axis='y', labelcolor="tomato")
        lines1, labels1 = ax_weekly.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax_weekly.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
        st.pyplot(fig_weekly)
        plt.close(fig_weekly)
    else:
        # No logged sessions yet — show projected
        weekly_hours  = [sh, sh, max(sh-1,1), max(sh-1,1), sh+1, sh+2, sh+2]
        weekly_scores = [past_val, past_val+1, past_val+2,
                         past_val+3, past_val+5, past_val+7, min(quiz_val,100)]

        fig_weekly, ax_weekly = plt.subplots(figsize=(6, 3))
        ax_twin = ax_weekly.twinx()
        ax_weekly.bar(days, weekly_hours, color="steelblue",
                      alpha=0.6, label="Study Hours")
        ax_twin.plot(days, weekly_scores, marker='o', color="tomato",
                     linewidth=2, label="Quiz Score (%)")
        ax_weekly.set_ylabel("Study Hours", color="steelblue")
        ax_twin.set_ylabel("Quiz Score (%)", color="tomato")
        ax_weekly.set_title("Weekly Performance (projected)")
        ax_weekly.tick_params(axis='y', labelcolor="steelblue")
        ax_twin.tick_params(axis='y', labelcolor="tomato")
        lines1, labels1 = ax_weekly.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax_weekly.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
        st.pyplot(fig_weekly)
        plt.close(fig_weekly)
        st.caption("ℹ️ Log sessions using Save Log to see real weekly data.")

    # ── Weekly Study Schedule ──────────────────────────────
    st.subheader("🗓 Weekly Study Schedule")
    sched_hours = [sh, sh, max(sh-1,1), max(sh-1,1), sh+1, sh+2, sh+2]
    fig_sched, ax_sched = plt.subplots(figsize=(5, 3))
    ax_sched.bar(days, sched_hours, color="mediumseagreen")
    ax_sched.set_ylabel("Study Hours")
    ax_sched.set_title("Recommended Study Hours Per Day")
    st.pyplot(fig_sched)
    plt.close(fig_sched)

    # ── Top Performing Students ────────────────────────────
    st.subheader("🏆 Top Performing Students")
    display_cols   = ["Student_ID", "Study_Time_Hours", "Attention_Span_Minutes",
                      "Past_Score_Percentage", "Quiz_Score_Percentage",
                      "Distraction_Level", "Study_Pattern"]
    available_cols = [c for c in display_cols if c in st.session_state.df.columns]
    top_df = (
        st.session_state.df[available_cols]
        .sort_values("Quiz_Score_Percentage", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )
    top_df.index = top_df.index + 1
    st.dataframe(top_df, use_container_width=True)


# ============================================================
# ADMIN PANEL
# ============================================================
elif page == "Admin Panel":
    st.title("🛠 System Management")

    st.subheader("📂 Upload New Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV dataset", type=["csv"],
        help="Required: Student_ID, Study_Time_Hours, Attention_Span_Minutes, "
             "Past_Score_Percentage, Quiz_Score_Percentage, Distraction_Level, Study_Pattern"
    )

    if uploaded_file:
        try:
            udf = pd.read_csv(uploaded_file)
            required = ["Study_Time_Hours", "Attention_Span_Minutes",
                        "Past_Score_Percentage", "Quiz_Score_Percentage",
                        "Distraction_Level", "Study_Pattern"]
            missing = [c for c in required if c not in udf.columns]
            if missing:
                st.error(f"❌ Missing columns: {missing}")
            else:
                st.session_state.uploaded_df = udf
                retrain_all(udf)
                st.success("✅ Dataset uploaded — all 5 Module 2 clusters retrained!")
        except Exception as e:
            st.error(f"❌ Error: {e}")

    # ── System Metrics ─────────────────────────────────────
    st.subheader("📊 System Metrics")
    try:
        days_since = "N/A"
        saved_last, _, _ = load_retrain_meta()
        if saved_last:
            now       = datetime.datetime.now()
            date_diff = (now.date() - saved_last.date()).days
            if date_diff == 0:
                total_seconds = int((now - saved_last).total_seconds())
                if total_seconds < 60:
                    days_since = "Just now"
                elif total_seconds < 3600:
                    days_since = f"{total_seconds // 60} min ago"
                else:
                    days_since = f"{total_seconds // 3600} hr ago"
            else:
                days_since = f"{date_diff} day(s)"

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Active Students",         st.session_state.df["Student_ID"].nunique())
        col2.metric("Study Sessions",          len(st.session_state.df))
        col3.metric("Model Accuracy",          f"{st.session_state.model_accuracy}%")
        col4.metric("Days Since Last Retrain", days_since,
                    help=f"Last retrain: {saved_last.strftime('%Y-%m-%d %H:%M') if saved_last else 'Never'}")
    except Exception as e:
        st.warning(f"⚠️ Metrics unavailable: {e}")

    # ── Model Retraining ───────────────────────────────────
    st.subheader("⚙️ Model Retraining")
    colA, colB = st.columns(2)

    if colA.button("⚡ Quick Retrain"):
        try:
            old_accuracy = st.session_state.model_accuracy
            retrain_all(st.session_state.df)
            new_accuracy = st.session_state.model_accuracy
            st.session_state.retrain_count += 1
            st.session_state.last_retrain_time = datetime.datetime.now()
            st.session_state.retrain_log.append({
                "Time": st.session_state.last_retrain_time.strftime("%Y-%m-%d %H:%M:%S"),
                "Type": "Quick Retrain"
            })
            save_retrain_meta()
            st.success("✅ Quick retrain complete — all 5 clusters updated!")
            delta = round(new_accuracy - old_accuracy, 1)
            if delta > 0:
                st.success(f"📈 Accuracy improved: {old_accuracy}% → {new_accuracy}% (+{delta}%)")
            elif delta < 0:
                st.warning(f"📉 Accuracy changed: {old_accuracy}% → {new_accuracy}% ({delta}%)")
            else:
                st.info(f"ℹ️ Accuracy stable at {new_accuracy}%")
        except Exception as e:
            st.error(f"❌ Failed: {e}")

    if colB.button("🔁 Full Retrain"):
        if st.session_state.uploaded_df is not None:
            try:
                old_accuracy = st.session_state.model_accuracy
                retrain_all(st.session_state.uploaded_df)
                new_accuracy = st.session_state.model_accuracy
                st.session_state.retrain_count += 1
                st.session_state.last_retrain_time = datetime.datetime.now()
                st.session_state.retrain_log.append({
                    "Time": st.session_state.last_retrain_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "Type": "Full Retrain"
                })
                save_retrain_meta()
                st.success("✅ Full retrain complete using uploaded dataset!")
                delta = round(new_accuracy - old_accuracy, 1)
                if delta > 0:
                    st.success(f"📈 Accuracy improved: {old_accuracy}% → {new_accuracy}% (+{delta}%)")
                elif delta < 0:
                    st.warning(f"📉 Accuracy changed: {old_accuracy}% → {new_accuracy}% ({delta}%)")
                else:
                    st.info(f"ℹ️ Accuracy stable at {new_accuracy}%")
            except Exception as e:
                st.error(f"❌ Failed: {e}")
        else:
            st.warning("⚠️ No dataset uploaded. Please upload a CSV first.")

    if st.session_state.retrain_log:
        st.subheader("📜 Retrain History")
        log_df = pd.DataFrame(st.session_state.retrain_log)[["Time", "Type"]]
        st.dataframe(log_df, use_container_width=True)

    # ── Dataset Preview ────────────────────────────────────
    st.subheader("📋 Dataset Preview")
    preview_df = st.session_state.uploaded_df if st.session_state.uploaded_df is not None \
        else load_default_data()
    st.dataframe(preview_df, use_container_width=True)
