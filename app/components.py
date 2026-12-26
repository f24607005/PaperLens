
import streamlit as st

def load_custom_css():
    st.markdown("""
    <style>
    .stApp {
        background-color: #f7f8fc;
    }

    .main-title {
        font-size: 38px;
        font-weight: 750;
        color: #24345c;
        margin-bottom: 0px;
    }

    .subtitle {
        color: #667085;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #24345c;
        font-size: 21px;
        font-weight: 650;
    }

    .result-box {
        background-color: #ffffff;
        border: 1px solid #dce2ef;
        border-radius: 12px;
        padding: 22px;
        color: #26334d;
        font-size: 16px;
    }

    .footer {
        text-align: center;
        color: #8992a5;
        font-size: 13px;
        padding-top: 35px;
    }
    </style>
    """, unsafe_allow_html=True)
