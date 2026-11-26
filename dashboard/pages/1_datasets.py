"""
Page 1: Dataset Overview
========================
Displays statistics and visualizations for each dataset.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

st.set_page_config(page_title="Datasets", page_icon="📊", layout="wide")
st.title("Dataset Overview")

DATASETS = {
    "CICIDS2017": {
        "description": "Canadian Institute for Cybersecurity IDS 2017",
        "year": 2017,
        "features": 78,
        "attacks": ["DoS Hulk", "DoS GoldenEye", "DoS Slowloris", "DoS Slowhttptest",
                     "Heartbleed", "FTP-Patator", "SSH-Patator", "Web Attack - Brute Force",
                     "Web Attack - XSS", "Web Attack - SQL Injection", "Infiltration",
                     "Bot", "PortScan", "DDoS"],
        "loader": "cicids2017",
    },
    "UNSW-NB15": {
        "description": "University of New South Wales Network-Based 2015",
        "year": 2015,
        "features": 49,
        "attacks": ["Fuzzers", "Analysis", "Backdoors", "DoS", "Exploits",
                     "Generic", "Reconnaissance", "Shellcode", "Worms"],
        "loader": "unsw_nb15",
    },
    "NSL-KDD": {
        "description": "NSL-KDD (improved KDD Cup 99)",
        "year": 2009,
        "features": 41,
        "attacks": ["DoS", "Probe", "R2L", "U2R"],
        "loader": "nsl_kdd",
    },
}

selected = st.selectbox("Select Dataset", list(DATASETS.keys()))
info = DATASETS[selected]

col1, col2, col3 = st.columns(3)
col1.metric("Year", info["year"])
col2.metric("Features", info["features"])
col3.metric("Attack Types", len(info["attacks"]))

st.markdown(f"**Description:** {info['description']}")
st.markdown(f"**Attack Types:** {', '.join(info['attacks'])}")

# Try to load actual data for more detailed statistics
st.subheader("Load Dataset for Detailed Analysis")

try:
    from src.data.loader import load_dataset

    if st.button(f"Load {selected} data"):
        with st.spinner(f"Loading {selected}..."):
            df = load_dataset(info["loader"])

        st.success(f"Loaded {len(df):,} flows")

        # Class distribution
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Binary Distribution")
            binary_counts = df["label"].value_counts()
            fig = px.pie(
                names=["Benign", "Attack"],
                values=[binary_counts.get(0, 0), binary_counts.get(1, 0)],
                title="Benign vs Attack",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Attack Type Distribution")
            attack_counts = df["attack_type"].value_counts()
            fig = px.bar(
                x=attack_counts.index, y=attack_counts.values,
                title="Attack Types",
                labels={"x": "Attack Type", "y": "Count"},
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

        # Basic statistics
        st.subheader("Feature Statistics")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        st.dataframe(df[numeric_cols].describe().T, height=400)

except ImportError:
    st.warning("Install dependencies first: `pip install -r requirements.txt`")
except Exception as e:
    st.error(f"Error loading data: {e}")
