import streamlit as st

st.set_page_config(
    page_title="StudyTrack — AI Study Habit Recommender",
    page_icon="📚",
    layout="wide"
)

# ══════════════════════════════════════════════════════════════════════
# CREDENTIALS
# ══════════════════════════════════════════════════════════════════════
USERS = {
    "admin":   {"password": "admin123",   "role": "admin"},
    "student": {"password": "student123", "role": "student"},
}

# ══════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "role" not in st.session_state:
    st.session_state.role = None
if "username" not in st.session_state:
    st.session_state.username = None


# ══════════════════════════════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════════════════════════════
def show_login():
    st.title("📚 StudyTrack — AI Study Habit Recommender")
    st.markdown("---")

    col_left, col_mid, col_right = st.columns([1, 1.2, 1])

    with col_mid:
        st.markdown("### 🔐 Login")
        st.markdown(" ")

        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", placeholder="Enter your password")

        st.markdown(" ")
        login_btn = st.button("Login", use_container_width=True)

        if login_btn:
            if username in USERS and USERS[username]["password"] == password:
                st.session_state.logged_in = True
                st.session_state.role      = USERS[username]["role"]
                st.session_state.username  = username
                st.rerun()
            else:
                st.error("❌ Invalid username or password.")



# ══════════════════════════════════════════════════════════════════════
# HOME PAGE AFTER LOGIN
# ══════════════════════════════════════════════════════════════════════
def show_home():
    role     = st.session_state.role
    username = st.session_state.username

    # ── Sidebar: user info + logout ───────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        if role == "admin":
            st.success(f"👨‍🏫 Admin: **{username}**")
        else:
            st.info(f"👨‍🎓 Student: **{username}**")

        st.markdown("**Access:**")
        if role == "admin":
            st.markdown("✅ Module 1 — EDA")
            st.markdown("✅ Module 2 — Clustering")
            st.markdown("✅ Module 3 — Recommendation")
            st.markdown("✅ Module 4 — Student UI + Admin Panel")
        else:
            st.markdown("🔒 Module 1 — EDA *(Admin only)*")
            st.markdown("🔒 Module 2 — Clustering *(Admin only)*")
            st.markdown("✅ Module 3 — Recommendation")
            st.markdown("✅ Module 4 — Student Interface")

        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.role      = None
            st.session_state.username  = None
            st.rerun()

    # ── Main content ──────────────────────────────────────────────────
    st.title("📚 StudyTrack — AI-Based Student Study Habit Recommender")
    st.markdown("---")

    if role == "admin":
        st.success(f"Welcome back, **{username}**! You have full admin access.")
        st.markdown("""
        As an **Admin / Teacher**, you have access to all 4 modules:
        - 📊 **Module 1** — Explore and analyze the full student dataset
        - 🔵 **Module 2** — View all behavior cluster visualizations
        - 🧠 **Module 3** — View recommendations for any student
        - 🛠 **Module 4** — Manage student logs, upload datasets, retrain models
        """)
    else:
        st.info(f"Welcome, **{username}**! You have student access.")
        st.markdown("""
        As a **Student**, you have access to:
        - 🧠 **Module 3** — View your personalized study recommendations
        - 🛠 **Module 4** — Log your study sessions and track your performance

        *Module 1 and Module 2 are accessible to Admin/Teacher only.*
        """)

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(f"""
    ### 📊 Module 1
    **Data Preprocessing & EDA**
    - Dataset loading & cleaning
    - Distribution analysis
    - Correlation heatmap
    - Study habit dashboard

    {'✅ *Admin access*' if role == 'admin' else '🔒 *Admin only*'}
    """)

    col2.markdown(f"""
    ### 🔵 Module 2
    **Clustering & Pattern Detection**
    - KMeans clustering (5 models)
    - Agglomerative clustering
    - Interactive scatter plots
    - Student behaviour insights

    {'✅ *Admin access*' if role == 'admin' else '🔒 *Admin only*'}
    """)

    col3.markdown(f"""
    ### 🧠 Module 3
    **Recommendation Engine**
    - Cluster-based recommendations
    - Optimal study time slots
    - Weekly study schedule
    - Productivity scoring

    ✅ *All users*
    """)

    col4.markdown(f"""
    ### 🛠 Module 4
    **Student UI + Admin Panel**
    - Study behavior tracker
    - Performance progress charts
    {'- Admin model retraining' if role == 'admin' else ''}
    {'- Dataset management' if role == 'admin' else ''}

    ✅ *All users {'(full access)' if role == 'admin' else '(Student Interface only)'}*
    """)

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate between modules.")


# ══════════════════════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    show_login()
else:
    show_home()
