import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# --- PAGE CONFIGURATION & SESSION STATE ---
st.set_page_config(page_title="Nexus AI Core", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

# Initialize Session State for History
if 'history_df' not in st.session_state:
    st.session_state.history_df = pd.DataFrame(
        columns=['Timestamp', 'Age', 'Orders', 'Tickets', 'Satisfaction', 'Churn Risk', 'Expected LTV', 'AI Segment'])

# --- MODERN ENTERPRISE CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&display=swap');

    .main { background-color: #f8fafc; font-family: 'Outfit', sans-serif; }
    h1, h2, h3 { font-family: 'Outfit', sans-serif; font-weight: 900; letter-spacing: -0.5px; }

    /* Top Status Bar */
    .status-bar { background: #0f172a; color: #f8fafc; padding: 10px 20px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; font-weight: 500; font-size: 0.95rem; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); }
    .status-indicator { display: inline-block; width: 10px; height: 10px; background-color: #10b981; border-radius: 50%; margin-right: 8px; box-shadow: 0 0 8px #10b981; }

    /* Glass Cards */
    .glass-card { background: white; padding: 25px; border-radius: 16px; border: 1px solid #e2e8f0; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.05); text-align: center; transition: all 0.3s ease; }
    .glass-card:hover { transform: translateY(-5px); box-shadow: 0 20px 25px -5px rgba(0,0,0,0.1); }

    .card-title { color: #64748b; font-size: 0.85rem; text-transform: uppercase; font-weight: 700; letter-spacing: 1px; margin-bottom: 10px;}
    .card-value { color: #0f172a; font-size: 2.8rem; font-weight: 900; line-height: 1.1; }

    /* Dynamic Action Box */
    .action-box { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 25px; border-radius: 16px; color: white; margin-top: 20px; border-left: 6px solid #3b82f6; display: flex; align-items: center; justify-content: space-between; }
    .action-text h4 { color: #94a3b8; font-size: 1rem; margin: 0 0 5px 0; text-transform: uppercase; letter-spacing: 1px; }
    .action-text p { font-size: 1.3rem; font-weight: 700; margin: 0; color: #f8fafc; }

    /* Sidebar styling */
    [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e2e8f0; }
    .sidebar-header { text-align: center; margin-bottom: 20px; }
    </style>
""", unsafe_allow_html=True)


# --- LOAD MODELS ---
@st.cache_resource
def load_resources():
    try:
        c_mod = joblib.load('model/churn_model.pkl')
        s_mod = joblib.load('model/spend_model.pkl')
        seg_mod = joblib.load('model/segment_model.pkl')
        sclr = joblib.load('model/scaler.pkl')
        data = pd.read_csv('data/ecommerce_data.csv')
        return c_mod, s_mod, seg_mod, sclr, data
    except Exception as e:
        return None, None, None, None, None


churn_model, spend_model, segment_model, scaler, df = load_resources()

if df is None:
    st.error("⚠️ AI Models Offline. Run 'train_models.py' first.")
    st.stop()

# --- SIDEBAR: CONTROL PANEL ---
with st.sidebar:
    st.markdown("<div class='sidebar-header'>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/2060/2060284.png", width=70)
    st.markdown("<h2 style='margin-bottom:0;'>Nexus AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Control Panel</p></div>", unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigation", ["⚡ Live Prediction Dashboard", "📊 Deep EDA Visuals"])
    st.divider()

    if page == "⚡ Live Prediction Dashboard":
        st.markdown("### 🎛️ Input Parameters")
        with st.form("input_form", clear_on_submit=False):
            age = st.number_input("Customer Age", 18, 100, 32)
            gender = st.selectbox("Gender", ["Female", "Male"])
            days_since = st.slider("Days Since Last Order", 1, 365, 110)
            total_orders = st.number_input("Total Past Orders", 1, 100, 5)
            support_tickets = st.number_input("Support Tickets Opened", 0, 50, 15)
            satisfaction = st.select_slider("Satisfaction Score", options=[1, 2, 3, 4, 5], value=2)

            submit_btn = st.form_submit_button("🚀 Run AI Engine", use_container_width=True)

# ==========================================
# MODULE 1: LIVE PREDICTION DASHBOARD
# ==========================================
if page == "⚡ Live Prediction Dashboard":
    current_time = datetime.now().strftime("%A, %d %b %Y | %I:%M %p")
    st.markdown(f"""
        <div class="status-bar">
            <div><span class="status-indicator"></span> System Secure & Online</div>
            <div>🕒 {current_time}</div>
        </div>
    """, unsafe_allow_html=True)

    st.title("Customer Intelligence Dashboard")
    st.markdown("Real-time telemetry and risk assessment.")

    if 'submit_btn' in locals() and submit_btn:
        with st.spinner("Processing neural matrices..."):
            g_encoded = 0 if gender == "Female" else 1
            input_data = pd.DataFrame([[age, g_encoded, days_since, total_orders, support_tickets, satisfaction]],
                                      columns=['Customer_Age', 'Gender', 'Days_Since_Last_Order', 'Total_Orders',
                                               'Support_Tickets', 'Satisfaction_Score'])

            input_scaled = scaler.transform(input_data)

            churn_prob = churn_model.predict_proba(input_scaled)[0][1] * 100
            pred_spend = spend_model.predict(input_scaled)[0]
            expected_loss = pred_spend * (churn_prob / 100)

            segment_id = segment_model.predict(input_scaled)[0]
            segments = {0: "👑 VIP Loyalist", 1: "⚠️ Flight Risk", 2: "🏷️ Bargain Hunter"}
            cust_segment = segments.get(segment_id, "Standard")

            new_record = pd.DataFrame([{
                'Timestamp': datetime.now().strftime("%H:%M:%S"),
                'Age': age,
                'Orders': total_orders,
                'Tickets': support_tickets,
                'Satisfaction': satisfaction,
                'Churn Risk': f"{churn_prob:.1f}%",
                'Expected LTV': f"${pred_spend:.2f}",
                'AI Segment': cust_segment
            }])
            st.session_state.history_df = pd.concat([new_record, st.session_state.history_df], ignore_index=True)

            st.markdown("<br>", unsafe_allow_html=True)
            col_chart, col_metrics = st.columns([1.2, 2], gap="large")

            with col_chart:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=churn_prob,
                    title={'text': "CHURN RISK", 'font': {'size': 18, 'color': '#64748b'}},
                    number={'suffix': "%", 'font': {'size': 45, 'color': '#0f172a', 'weight': 'bold'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#ef4444" if churn_prob > 50 else "#10b981"},
                        'bgcolor': "white",
                        'borderwidth': 0,
                        'steps': [
                            {'range': [0, 40], 'color': '#dcfce7'},
                            {'range': [40, 70], 'color': '#fef08a'},
                            {'range': [70, 100], 'color': '#fee2e2'}],
                    }
                ))
                fig_gauge.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_metrics:
                st.markdown("<br>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(
                        f'<div class="glass-card"><div class="card-title">Expected Lifetime Value</div><div class="card-value" style="color:#2563eb;">${pred_spend:,.0f}</div></div>',
                        unsafe_allow_html=True)
                with m2:
                    st.markdown(
                        f'<div class="glass-card"><div class="card-title">Revenue At Risk</div><div class="card-value" style="color:#e11d48;">${expected_loss:,.0f}</div></div>',
                        unsafe_allow_html=True)

            if churn_prob > 60:
                strategy = "URGENT: Trigger 'Win-back' Klaviyo flow. Alert Customer Success."
            else:
                strategy = "SAFE: Add to VIP list. Send early-access product release emails."

            st.markdown(f"""
                <div class="action-box">
                    <div class="action-text">
                        <h4>AI Recommended Action • {cust_segment}</h4>
                        <p>{strategy}</p>
                    </div>
                    <div style="font-size:3rem;">{"🚨" if churn_prob > 60 else "✅"}</div>
                </div>
            """, unsafe_allow_html=True)

    else:
        st.info("👈 Enter customer parameters in the sidebar control panel and click 'Run AI Engine' to begin analysis.")

    st.markdown("<br><hr><br>", unsafe_allow_html=True)
    st.markdown("### 🗄️ System Prediction History")

    if not st.session_state.history_df.empty:
        st.dataframe(st.session_state.history_df, use_container_width=True, hide_index=True)
        csv = st.session_state.history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Session Report (CSV)",
            data=csv,
            file_name=f"AI_Log_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )
    else:
        st.caption("No predictions made in this session yet. Records will appear here automatically.")

# ==========================================
# MODULE 2: ADVANCED EDA
# ==========================================
elif page == "📊 Deep EDA Visuals":
    st.title("Data Intelligence & EDA")
    st.markdown("Deep-dive visualizations powered by Plotly.")

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Records Analyzed", f"{len(df):,}")
    k2.metric("Global Churn Rate", f"{(df['Churn'].sum() / len(df)) * 100:.1f}%")
    k3.metric("Avg. Order Value (LTV)", f"${df['Total_Spend'].mean():,.0f}")

    st.divider()

    # --- ADDED: RAW DATASET PREVIEW ---
    st.markdown("### 📁 Live Dataset Telemetry (Sample)")
    st.markdown("Real-time snapshot of the pre-processed enterprise database.")
    st.dataframe(df.head(100), use_container_width=True, height=300)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        corr = df[['Customer_Age', 'Days_Since_Last_Order', 'Total_Orders', 'Support_Tickets', 'Satisfaction_Score',
                   'Churn']].corr()
        fig_heat = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                             title="Feature Correlation Heatmap")
        st.plotly_chart(fig_heat, use_container_width=True)

    with c2:
        df_3d = df.sample(800, random_state=42)
        df_3d['Status'] = df_3d['Churn'].map({0: 'Safe', 1: 'Risk'})
        fig_3d = px.scatter_3d(df_3d, x='Total_Orders', y='Total_Spend', z='Days_Since_Last_Order',
                               color='Status', color_discrete_map={'Safe': '#2563eb', 'Risk': '#ef4444'},
                               opacity=0.7, size_max=5, title="3D Spend vs Recency Matrix")
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        st.plotly_chart(fig_3d, use_container_width=True)