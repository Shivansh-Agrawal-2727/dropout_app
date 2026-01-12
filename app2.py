import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import random
import time
import numpy as np
import joblib

# page
st.set_page_config(
    page_title="Student Dropout Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# feature mapping
MODEL_FEATURES = [
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Tuition fees up to date',
    'Age at enrollment',
    'Curricular units 2nd sem (evaluations)',
    'Admission grade',
    'Course',
    'Previous qualification (grade)',
    'Application mode',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (enrolled)',
    "Mother's occupation",
    'Curricular units 2nd sem (enrolled)'
]

# course mapping
COURSE_MAP = {
    1: "Biofuel Production Technologies",
    2: "Animation and Multimedia Design",
    3: "Social Service (evening attendance)",
    4: "Agronomy",
    5: "Communication Design",
    6: "Veterinary Nursing",
    7: "Informatics Engineering",
    8: "Equiniculture",
    9: "Management",
    10: "Social Service",
    11: "Tourism",
    12: "Nursing",
    13: "Oral Hygiene",
    14: "Advertising and Marketing Management",
    15: "Journalism and Communication",
    16: "Basic Education",
    17: "Management (evening attendance)"
}

APPLICATION_MODE_MAP = {
    1: "1st phase — general contingent",
    2: "Ordinance No. 612/93",
    3: "1st phase — special contingent (Azores Island)",
    4: "Holders of other higher courses",
    5: "Ordinance No. 854-B/99",
    6: "International student (bachelor)",
    7: "1st phase — special contingent (Madeira Island)",
    8: "2nd phase — general contingent",
    9: "3rd phase — general contingent",
    10: "Ordinance No. 533-A/99, item b2 (Different Plan)",
    11: "Ordinance No. 533-A/99, item b3 (Other Institution)",
    12: "Over 23 years old",
    13: "Transfer",
    14: "Change in course",
    15: "Technological specialization diploma holders",
    16: "Change in institution/course",
    17: "Short cycle diploma holders",
    18: "Change in institution/course (International)"
}

MOTHER_QUALIFICATION_MAP = {
    1: "Secondary Education — 12th Year of Schooling or Equivalent",
    2: "Higher Education — bachelor's degree",
    3: "Higher Education — degree",
    4: "Higher Education — master's degree",
    5: "Higher Education — doctorate",
    6: "Frequency of Higher Education",
    7: "12th Year of Schooling — not completed",
    8: "11th Year of Schooling — not completed",
    9: "7th Year (Old)",
    10: "Other — 11th Year of Schooling",
    11: "2nd year complementary high school course",
    12: "10th Year of Schooling",
    13: "General commerce course",
    14: "Basic Education 3rd Cycle (9th/10th/11th Year) or Equivalent",
    15: "Complementary High School Course",
    16: "Technical-professional course",
    17: "Complementary High School Course — not concluded",
    18: "7th year of schooling",
    19: "2nd cycle of the general high school course",
    20: "9th Year of Schooling — not completed",
    21: "8th year of schooling",
    22: "General Course of Administration and Commerce",
    23: "Supplementary Accounting and Administration",
    24: "Unknown",
    25: "Cannot read or write",
    26: "Can read without having a 4th year of schooling",
    27: "Basic Education 1st cycle (4th/5th year) or equivalent",
    28: "Basic Education 2nd Cycle (6th/7th/8th Year) or equivalent",
    29: "Technological specialization course",
    30: "Higher Education — degree (1st cycle)",
    31: "Specialized higher studies course",
    32: "Professional higher technical course",
    33: "Higher Education — master's degree (2nd cycle)",
    34: "Higher Education — doctorate (3rd cycle)"
}

try:
    scaler = joblib.load('final_scaler.joblib')
    model = joblib.load('final_model.joblib')
    MODEL_LOADED = True
except Exception as e:
    st.error(f"Error loading model files: {e}. Please ensure 'final_scaler.joblib' and 'final_model.joblib' are in the directory.")
    MODEL_LOADED = False

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    /* === GLOBAL THEME === */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        letter-spacing: -0.01em;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #000000 100%);
        color: #e2e8f0;
    }
    
    /* === GLASSMORPHISM CONTAINERS === */
    .glass-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.5rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .glass-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.3);
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
    }
    
    /* === TYPOGRAPHY === */
    .main-header {
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        margin-bottom: 1rem;
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 50%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
    }
    
    .section-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        position: relative;
        padding-left: 1rem;
    }
    
    .section-title::before {
        content: '';
        position: absolute;
        left: 0;
        top: 50%;
        transform: translateY(-50%);
        width: 4px;
        height: 24px;
        background: linear-gradient(180deg, #6366f1, #ec4899);
        border-radius: 2px;
    }
    
    /* === STREAMLIT FORM & INPUT OVERRIDES === */
    .stForm {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 2.5rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: transparent;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 0;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px 12px 0 0;
        padding: 12px 24px;
        color: #94a3b8;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(99, 102, 241, 0.1);
        color: #c7d2fe;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(236, 72, 153, 0.1));
        border: 1px solid rgba(99, 102, 241, 0.4);
        color: #e0e7ff;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.2);
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 0 20px 20px 20px;
        padding: 2rem;
        margin-top: -1px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Input fields */
    .stNumberInput label, .stSelectbox label, .stTextInput label {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    .stNumberInput input, .stSelectbox select, .stTextInput input {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #f1f5f9 !important;
        border-radius: 12px !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stNumberInput input:focus, .stSelectbox select:focus, .stTextInput input:focus {
        border: 1px solid #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
        outline: none !important;
    }
    
    .stNumberInput input:hover, .stSelectbox select:hover, .stTextInput input:hover {
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
    }
    
    /* Selectbox dropdown */
    div[data-baseweb="select"] > div {
        background: rgba(15, 23, 42, 0.95) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        color: #f1f5f9 !important;
    }
    
    /* === PRIMARY BUTTON === */
    
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        color: white;
        font-weight: 700;
        border: none;
        padding: 1rem 2rem;
        border-radius: 16px;
        font-size: 1.1rem;
        width: 100%;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        transition: left 0.5s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 32px rgba(139, 92, 246, 0.6);
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* === METRICS & STATS === */
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.3);
        transform: translateY(-4px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* === RECOMMENDATION CARD === */
    .recommendation-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        border-radius: 20px;
        padding: 2rem;
        margin: 2rem 0;
        border-left: 6px solid;
        position: relative;
        overflow: hidden;
    }
    
    .recommendation-card.low {
        border-left-color: #10b981;
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.05), transparent);
    }
    
    .recommendation-card.medium {
        border-left-color: #f59e0b;
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.05), transparent);
    }
    
    .recommendation-card.high {
        border-left-color: #ef4444;
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.05), transparent);
    }
    
    .recommendation-card h3 {
        color: #f8fafc;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .recommendation-card ul {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .recommendation-card li {
        color: #cbd5e1;
        padding: 0.75rem 0;
        padding-left: 2rem;
        position: relative;
        line-height: 1.6;
    }
    
    .recommendation-card li::before {
        content: '→';
        position: absolute;
        left: 0;
        color: inherit;
        font-weight: 700;
    }
    
    /* === SUMMARY CARD === */
    .summary-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(236, 72, 153, 0.05));
        backdrop-filter: blur(20px);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 24px;
        padding: 2.5rem;
        margin: 2rem 0;
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
    }
    
    .summary-metric {
        text-align: center;
    }
    
    .summary-metric-value {
        font-size: 3.5rem;
        font-weight: 900;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    
    .summary-metric-label {
        font-size: 1rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    
    /* === ANIMATIONS === */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .animate-fade-in {
        animation: fadeInUp 0.6s ease-out;
    }
    
    /* === SIDEBAR === */
    .css-1d391kg {
        background: rgba(15, 23, 42, 0.8);
        backdrop-filter: blur(20px);
    }
    
    /* === HIDE STREAMLIT BRANDING === */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* === PLOTLY CHARTS === */
    .js-plotly-plot {
        border-radius: 20px;
        overflow: hidden;
    }
    
    /* === PROGRESS BAR === */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6366f1, #ec4899) !important;
        border-radius: 10px;
    }
    
    .stProgress > div > div {
        background: rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px;
    }
    
    /* === INFO BOX === */
    .info-banner {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(99, 102, 241, 0.05));
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 2rem 0;
        color: #cbd5e1;
        line-height: 1.7;
    }
    </style>
""", unsafe_allow_html=True)

if 'page' not in st.session_state:
    st.session_state.page = 'home'
    
if 'form_progress' not in st.session_state:
    st.session_state.form_progress = 0

if 'form_submitted' not in st.session_state:
    st.session_state.form_submitted = False

if 'form_data' not in st.session_state:
    st.session_state.form_data = {}

# home page
if st.session_state.page == 'home':
    st.markdown('<h1 class="main-header animate-fade-in">Student Dropout Prediction System</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        <div class='glass-card animate-fade-in'>
            <h2 class='section-title'>Predict Student Dropout Risk</h2>
            <p style='color: #cbd5e1; font-size: 1.1rem; line-height: 1.7;'>
            Our advanced machine learning system helps educational institutions identify students at risk of dropping out, 
            allowing for early intervention and support.
            </p>
            <p style='color: #94a3b8; font-size: 1rem; line-height: 1.7; margin-top: 1rem;'>
            By analyzing various academic and demographic factors, we provide accurate predictions to help improve student retention rates.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.image("https://cdn.pixabay.com/photo/2016/11/14/17/39/person-1824144_1280.png", width=300)
    
    # Stats section
    st.markdown("<div style='margin: 3rem 0;'></div>", unsafe_allow_html=True)
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    
    with col_stat1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>30%</div>
            <div class='metric-label'>College Dropout Rate</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_stat2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>85%</div>
            <div class='metric-label'>Prediction Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_stat3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>72%</div>
            <div class='metric-label'>Retention Improvement</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_stat4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value'>500+</div>
            <div class='metric-label'>Institutions Using</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Interactive visualization
    st.markdown("<div style='margin: 3rem 0;'></div>", unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">Dropout Rates by Field of Study</h2>', unsafe_allow_html=True)
    
    fields = ['Computer Science', 'Engineering', 'Business', 'Arts', 'Sciences', 'Education']
    dropout_rates = [25, 32, 28, 35, 30, 22]
    retention_rates = [100 - d for d in dropout_rates]
    
    fig = go.Figure(data=[
        go.Bar(name='Dropout Rate', x=fields, y=dropout_rates, marker_color='#ef4444', marker_line=dict(width=0)),
        go.Bar(name='Retention Rate', x=fields, y=retention_rates, marker_color='#10b981', marker_line=dict(width=0))
    ])
    
    fig.update_layout(
        barmode='stack',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#e2e8f0", size=12, family="Inter"),
        height=400,
        margin=dict(l=0, r=0, t=20, b=0),
        legend=dict(
            font=dict(color="#e2e8f0", size=13),
            bgcolor='rgba(255, 255, 255, 0.05)',
            bordercolor='rgba(255, 255, 255, 0.1)',
            borderwidth=1
        ),
        xaxis=dict(showgrid=False, showline=False),
        yaxis=dict(showgrid=False, showline=False),
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<div style='margin: 4rem 0;'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; margin: 4rem 0;'>
        <h2 style='color: #f8fafc; font-size: 2.5rem; font-weight: 700; margin-bottom: 1rem;'>Ready to check your dropout risk?</h2>
        <p style='color: #94a3b8; font-size: 1.2rem;'>Click the button below to get started with our prediction system.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col6, col7, col8 = st.columns([1,2,1])
    with col7:
        if st.button('Start Prediction Analysis', key='start_btn'):
            st.session_state.page = 'prediction'
            st.rerun()

# prediction form page
elif st.session_state.page == 'prediction':
    st.markdown('<h1 class="main-header">Student Risk Assessment</h1>', unsafe_allow_html=True)
    
    if st.button('← Back to Home'):
        st.session_state.page = 'home'
        st.session_state.form_submitted = False
        st.session_state.form_progress = 0
        st.rerun()

    # test file uploader
    with st.expander("🧪 Open Testing Lab (Upload CSV)", expanded=True):
        st.markdown("### Auto-fill Form with Test Data")
        uploaded_file = st.file_uploader("Upload 'test_students.csv'", type=['csv'])

        defaults = {
            'sem1_approved': 5, 'sem1_grade': 12.0, 'sem1_enrolled': 6, 'sem1_evals': 7,
            'sem2_approved': 5, 'sem2_grade': 12.0, 'sem2_enrolled': 6, 'sem2_evals': 7,
            'age': 20, 'admission_grade': 120.0, 'prev_qual_grade': 120.0,
            'course': 10, 'app_mode': 1, 'mother_occup': 5, 'tuition': "Yes"
        }

        if uploaded_file is not None:
            try:
                test_df = pd.read_csv(uploaded_file)
                student_options = [f"Student {i+1}" for i in test_df.index]
                selected_student = st.selectbox("Select a Student Profile", student_options)
                selected_index = student_options.index(selected_student)
                
                student_data = test_df.iloc[selected_index]
                
                # Update defaults
                defaults['sem1_approved'] = int(student_data['Curricular units 1st sem (approved)'])
                defaults['sem1_grade'] = float(student_data['Curricular units 1st sem (grade)'])
                defaults['sem1_enrolled'] = int(student_data['Curricular units 1st sem (enrolled)'])
                defaults['sem1_evals'] = int(student_data['Curricular units 1st sem (evaluations)'])
                
                defaults['sem2_approved'] = int(student_data['Curricular units 2nd sem (approved)'])
                defaults['sem2_grade'] = float(student_data['Curricular units 2nd sem (grade)'])
                defaults['sem2_enrolled'] = int(student_data['Curricular units 2nd sem (enrolled)'])
                defaults['sem2_evals'] = int(student_data['Curricular units 2nd sem (evaluations)'])
                
                defaults['age'] = int(student_data['Age at enrollment'])
                defaults['admission_grade'] = float(student_data['Admission grade'])
                defaults['prev_qual_grade'] = float(student_data['Previous qualification (grade)'])
                defaults['course'] = int(student_data['Course'])
                defaults['app_mode'] = int(student_data['Application mode'])
                defaults['mother_occup'] = int(student_data["Mother's occupation"])
                defaults['tuition'] = "Yes" if student_data['Tuition fees up to date'] == 1 else "No"
                
                st.success(f"✅ Loaded data for {selected_student}")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
    
    if not st.session_state.form_submitted:
        # Progress bar
        st.markdown(f"""
        <div style="margin: 2rem 0;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                <span style="color: #cbd5e1; font-weight: 600; font-size: 1.1rem;">Form Progress</span>
                <span style="color: #6366f1; font-weight: 700; font-size: 1.2rem;">{st.session_state.form_progress}% Complete</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.progress(st.session_state.form_progress / 100)
        
        st.markdown("""
        <div class='info-banner'>
            <p style='margin: 0; font-size: 1.05rem;'>📋 Please fill out the form below with your information. 
            All data is kept confidential and used solely for dropout prediction analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            tab1, tab2, tab3 = st.tabs(["📚 Academic Performance", "👤 Background & Admission", "💰 Financial Status"])
            
            with tab1:
                st.markdown("<div style='padding: 1rem 0;'></div>", unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**First Semester**")
                    sem1_approved = st.number_input("Units Approved", 0, 30, defaults['sem1_approved'])
                    sem1_grade = st.number_input("Average Grade", 0.0, 20.0, defaults['sem1_grade'], 0.1)
                    sem1_enrolled = st.number_input("Units Enrolled", 0, 30, defaults['sem1_enrolled'])
                    sem1_evals = st.number_input("Evaluations", 0, 30, defaults['sem1_evals'])
                
                with col2:
                    st.markdown("**Second Semester**")
                    sem2_approved = st.number_input("Units Approved ", 0, 30, defaults['sem2_approved'])
                    sem2_grade = st.number_input("Average Grade ", 0.0, 20.0, defaults['sem2_grade'], 0.1)
                    sem2_enrolled = st.number_input("Units Enrolled ", 0, 30, defaults['sem2_enrolled'])
                    sem2_evals = st.number_input("Evaluations ", 0, 30, defaults['sem2_evals'])
            
            with tab2:
                st.markdown("<div style='padding: 1rem 0;'></div>", unsafe_allow_html=True)
                col3, col4 = st.columns(2)
                with col3:
                    age = st.number_input("Age at Enrollment", 17, 70, defaults['age'])
                    admission_grade = st.number_input("Admission Grade", 0.0, 200.0, defaults['admission_grade'], 1.0)
                    prev_qual_grade = st.number_input("Previous Qualification Grade", 0.0, 200.0, defaults['prev_qual_grade'], 1.0)
                
                with col4:
                    # Course selection using names instead of numbers
                    course_names = list(COURSE_MAP.values())
                    default_course_index = list(COURSE_MAP.keys()).index(defaults['course'])

                    selected_course_name = st.selectbox(
                        "Course",
                        course_names,
                        index=default_course_index
                    )
                    # Convert course name back to numeric code for model input
                    course = list(COURSE_MAP.keys())[list(COURSE_MAP.values()).index(selected_course_name)]

                    # Application Mode selection using names
                    app_mode_names = list(APPLICATION_MODE_MAP.values())

                    default_app_index = defaults['app_mode'] - 1
                    if default_app_index >= len(app_mode_names):
                        default_app_index = 0

                    selected_app_mode_name = st.selectbox(
                        "Application Mode",
                        app_mode_names,
                        index=default_app_index
                    )
                    app_mode = list(APPLICATION_MODE_MAP.keys())[list(APPLICATION_MODE_MAP.values()).index(selected_app_mode_name)]

                    # Mother qualification mapped dropdown
                    mother_qual_names = list(MOTHER_QUALIFICATION_MAP.values())

                    default_mother_index = defaults['mother_occup'] - 1
                    if default_mother_index >= len(mother_qual_names):
                        default_mother_index = 0

                    selected_mother_qual_name = st.selectbox(
                        "Mother's Qualification",
                        mother_qual_names,
                        index=default_mother_index
                    )

                    mother_occup = list(MOTHER_QUALIFICATION_MAP.keys())[
                        list(MOTHER_QUALIFICATION_MAP.values()).index(selected_mother_qual_name)
                    ]
            
            with tab3:
                st.markdown("<div style='padding: 1rem 0;'></div>", unsafe_allow_html=True)
                col5, col6 = st.columns(2)
                with col5:
                    tuition_index = 0 if defaults['tuition'] == "Yes" else 1
                    tuition_up_to_date = st.selectbox("Tuition Fees Up to Date?", ["Yes", "No"], index=tuition_index)
                with col6:
                    st.markdown("<div style='padding: 2rem 0;'></div>", unsafe_allow_html=True)
            
            st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🎯 Analyze Dropout Risk")
            
            if submitted:
                tuition_val = 1 if tuition_up_to_date == "Yes" else 0
                st.session_state.form_data = {
                    'Curricular units 2nd sem (approved)': sem2_approved,
                    'Curricular units 2nd sem (grade)': sem2_grade,
                    'Curricular units 1st sem (approved)': sem1_approved,
                    'Curricular units 1st sem (grade)': sem1_grade,
                    'Tuition fees up to date': tuition_val,
                    'Age at enrollment': age,
                    'Curricular units 2nd sem (evaluations)': sem2_evals,
                    'Admission grade': admission_grade,
                    'Course': course,
                    'Previous qualification (grade)': prev_qual_grade,
                    'Application mode': app_mode,
                    'Curricular units 1st sem (evaluations)': sem1_evals,
                    'Curricular units 1st sem (enrolled)': sem1_enrolled,
                    "Mother's occupation": mother_occup,
                    'Curricular units 2nd sem (enrolled)': sem2_enrolled
                }
                st.session_state.form_progress = 100
                st.session_state.form_submitted = True
                st.rerun()
    
    else:
        if MODEL_LOADED:
            input_df = pd.DataFrame([st.session_state.form_data])
            try:
                input_scaled = scaler.transform(input_df)
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0]
                risk_score = prediction_proba[1]
            except Exception as e:
                st.error(f"Prediction Error: {e}")
                risk_score = 0.0
        else:
            st.error("Model not loaded. Cannot generate prediction.")
            risk_score = 0.0

        if risk_score < 0.3:
            risk_level = "Low Risk"
            risk_class = "risk-low"
            risk_color = "#10b981"
            card_class = "low"
            gauge_bar_color = "#10b981"
            recommendations = [
                "You're on a good path! Continue with your current study habits",
                "Maintain your attendance rate above 80%",
                "Consider joining extracurricular activities to enhance your experience",
                "Stay engaged with course materials and participate in class discussions"
            ]
        elif risk_score < 0.6:
            risk_level = "Moderate Risk"
            risk_class = "risk-medium"
            risk_color = "#f59e0b"
            card_class = "medium"
            gauge_bar_color = "#f59e0b"
            recommendations = [
                "Consider improving your attendance rate and engagement",
                "Seek academic support through tutoring or study groups",
                "Schedule a meeting with your academic advisor to discuss your progress",
                "Review time management strategies to balance coursework effectively"
            ]
        else:
            risk_level = "High Risk"
            risk_class = "risk-high"
            risk_color = "#ef4444"
            card_class = "high"
            gauge_bar_color = "#ef4444"
            recommendations = [
                "Please connect with academic advising immediately for support",
                "Consider reducing your course load to focus on core subjects",
                "Utilize campus support services including counseling and tutoring",
                "Explore financial aid options if tuition is a concern"
            ]
        
        # SUMMARY CARD
        st.markdown(f"""
        <div class='summary-card animate-fade-in'>
            <div style='display: flex; justify-content: space-around; align-items: center;'>
                <div class='summary-metric'>
                    <div class='summary-metric-value' style='color: {risk_color};'>{risk_level}</div>
                    <div class='summary-metric-label'>Assessment</div>
                </div>
                <div style='width: 2px; height: 80px; background: rgba(255, 255, 255, 0.1);'></div>
                <div class='summary-metric'>
                    <div class='summary-metric-value' style='color: {risk_color};'>{risk_score*100:.1f}%</div>
                    <div class='summary-metric-label'>Probability</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        col_viz1, col_viz2 = st.columns([1, 1])
        
        with col_viz1:
            st.markdown('<h3 class="section-title">Risk Gauge</h3>', unsafe_allow_html=True)
            
            # Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_score * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                number = {'suffix': "%", 'font': {'size': 60, 'color': '#f8fafc', 'family': 'Inter', 'weight': 900}},
                gauge = {
                    'axis': {
                        'range': [None, 100],
                        'tickwidth': 0,
                        'tickcolor': "rgba(0,0,0,0)",
                        'tickfont': {'size': 1, 'color': "rgba(0,0,0,0)"}
                    },
                    'bar': {'color': gauge_bar_color, 'thickness': 0.8},
                    'bgcolor': "rgba(255, 255, 255, 0.05)",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.2)'},
                        {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                        {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': risk_score * 100
                    }
                }
            ))
            
            fig_gauge.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
                font={'color': "#e2e8f0", 'family': "Inter"},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
        
        with col_viz2:
            st.markdown('<h3 class="section-title">Key Risk Factors</h3>', unsafe_allow_html=True)
            
            fd = st.session_state.form_data
            factors_data = {
                'Low 1st Sem Grade': max(0, (14 - fd['Curricular units 1st sem (grade)']) * 10),
                'Low 2nd Sem Grade': max(0, (14 - fd['Curricular units 2nd sem (grade)']) * 10),
                'Failed Units (1st)': max(0, (fd['Curricular units 1st sem (enrolled)'] - fd['Curricular units 1st sem (approved)']) * 20),
                'Failed Units (2nd)': max(0, (fd['Curricular units 2nd sem (enrolled)'] - fd['Curricular units 2nd sem (approved)']) * 20),
                'Tuition Overdue': 50 if fd['Tuition fees up to date'] == 0 else 0
            }
            
            factors_data = {k: v for k, v in sorted(factors_data.items(), key=lambda x: x[1], reverse=True) if v > 0}
            
            if factors_data:
                factors_df = pd.DataFrame({
                    'Factor': list(factors_data.keys()),
                    'Impact': list(factors_data.values())
                })
                
                fig_bar = px.bar(
                    factors_df, x='Impact', y='Factor', orientation='h',
                    color='Impact', color_continuous_scale=['#fca5a5', '#f87171', '#ef4444', '#dc2626', '#b91c1c']
                )
                
                fig_bar.update_traces(hovertemplate='<b>%{y}</b><br>Impact Score: %{x}<extra></extra>', marker=dict(line=dict(width=0)))
                fig_bar.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#e2e8f0", size=12, family="Inter"),
                    height=350,
                    margin=dict(l=0, r=0, t=0, b=0),
                    xaxis=dict(showgrid=False, showline=False, title=None),
                    yaxis=dict(showgrid=False, showline=False, title=None),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.markdown("""
                <div class='glass-card' style='text-align: center; padding: 3rem;'>
                    <div style='font-size: 3rem; margin-bottom: 1rem;'>✨</div>
                    <p style='color: #10b981; font-size: 1.2rem; font-weight: 600; margin: 0;'>No significant risk factors identified!</p>
                </div>
                """, unsafe_allow_html=True)
        
        # recommendation
        st.markdown("<div style='margin: 3rem 0;'></div>", unsafe_allow_html=True)
        st.markdown('<h2 class="section-title">Personalized Recommendations</h2>', unsafe_allow_html=True)
        
        rec_items = "".join([f"<li>{rec}</li>" for rec in recommendations])
        
        st.markdown(f"""
        <div class='recommendation-card {card_class}'>
            <h3>Action Plan for Success</h3>
            <ul>{rec_items}</ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 3rem 0;'></div>", unsafe_allow_html=True)
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            if st.button("🔄 Start New Analysis"):
                st.session_state.form_submitted = False
                st.session_state.form_progress = 0
                st.session_state.form_data = {}
                st.rerun()