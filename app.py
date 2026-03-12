"""
Federated Learning Medical Image Compression - Web Dashboard
Main application entry point
"""

import streamlit as st
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Federated Learning Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stAlert {
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🏥 Federated Learning Medical Image Compression</h1>', unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "⚙️ Configuration", "🚀 Train Model", "📈 Results", "🔬 Evaluation", "📚 Documentation"]
)

# Home Page
if page == "🏠 Home":
    st.header("Welcome to Federated Learning Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>🔒</h2>
            <h3>Privacy-Preserving</h3>
            <p>Train without sharing raw patient data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>🗜️</h2>
            <h3>1024x Compression</h3>
            <p>Extreme compression with quality preservation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>🏥</h2>
            <h3>Multi-Hospital</h3>
            <p>Collaborative learning across institutions</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick stats
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 System Overview")
        st.markdown("""
        This dashboard provides an interactive interface for:
        
        - **Configure** federated learning parameters
        - **Train** 3D medical image compression models
        - **Monitor** real-time training progress
        - **Visualize** compression quality
        - **Evaluate** model performance
        - **Compare** different configurations
        
        ### 🎯 Key Features
        - Local federated learning simulation
        - 3D Convolutional Autoencoder architecture
        - FedAvg aggregation algorithm
        - Comprehensive metrics (PSNR, SSIM, MSE)
        - Interactive visualizations
        """)
    
    with col2:
        st.subheader("🚀 Quick Start")
        st.markdown("""
        ### Step 1: Configure
        Go to **⚙️ Configuration** to set up training parameters:
        - Number of clients
        - Federated rounds
        - Latent dimension
        - Learning rate
        
        ### Step 2: Train
        Navigate to **🚀 Train Model** to:
        - Start training with one click
        - Monitor real-time progress
        - View loss curves
        
        ### Step 3: Evaluate
        Check **📈 Results** and **🔬 Evaluation** to:
        - View compression quality
        - Compare original vs reconstructed images
        - Analyze performance metrics
        
        ### 📊 Current Status
        """)
        
        # Check if models exist
        saved_models_dir = Path("saved_models")
        if (saved_models_dir / "global_model_final.pt").exists():
            st.success("✅ Trained model available")
            st.info("📁 Last training completed successfully")
        else:
            st.warning("⚠️ No trained model found. Start training to create one.")
    
    st.markdown("---")
    
    # System info
    st.subheader("💻 System Information")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Project", "FL Medical Compression")
    
    with col2:
        import torch
        device = "CUDA" if torch.cuda.is_available() else "CPU"
        st.metric("Device", device)
    
    with col3:
        st.metric("Framework", "PyTorch")
    
    with col4:
        st.metric("Status", "Ready")

# Load respective pages based on selection
elif page == "⚙️ Configuration":
    from pages import configuration
    configuration.show()

elif page == "🚀 Train Model":
    from pages import train
    train.show()

elif page == "📈 Results":
    from pages import results
    results.show()

elif page == "🔬 Evaluation":
    from pages import evaluation
    evaluation.show()

elif page == "📚 Documentation":
    from pages import documentation
    documentation.show()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Federated Learning Dashboard**  
Version 1.0  
Built with Streamlit ❤️
""")
