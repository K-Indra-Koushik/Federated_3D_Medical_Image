"""
Configuration Page - Set training parameters
"""

import streamlit as st
import json
import os
from pathlib import Path


def show():
    st.header("⚙️ Training Configuration")
    st.markdown("Configure parameters for federated learning training")
    
    # Load existing config if available
    config_path = Path("logs/config.json")
    default_config = {
        "num_clients": 5,
        "num_rounds": 15,
        "local_epochs": 2,
        "client_fraction": 1.0,
        "latent_dim": 256,
        "samples_per_client": 20,
        "batch_size": 2,
        "learning_rate": 0.001,
        "device": "auto"
    }
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            saved_config = json.load(f)
            # Use saved config as default
            for key in default_config:
                if key in saved_config:
                    default_config[key] = saved_config[key]
    
    st.info("💡 Adjust these parameters to customize your federated learning training")
    
    # Create tabs for different configuration sections
    tab1, tab2, tab3, tab4 = st.tabs(["🏥 Federated Settings", "🧠 Model Settings", "📊 Data Settings", "⚡ Training Settings"])
    
    config = {}
    
    with tab1:
        st.subheader("Federated Learning Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config['num_clients'] = st.slider(
                "Number of Clients (Hospitals)",
                min_value=1,
                max_value=20,
                value=default_config['num_clients'],
                help="Number of simulated hospitals in the federated learning system"
            )
            
            config['num_rounds'] = st.slider(
                "Federated Rounds",
                min_value=1,
                max_value=50,
                value=default_config['num_rounds'],
                help="Number of communication rounds between server and clients"
            )
        
        with col2:
            config['local_epochs'] = st.slider(
                "Local Epochs per Round",
                min_value=1,
                max_value=10,
                value=default_config['local_epochs'],
                help="Number of training epochs each client performs locally"
            )
            
            config['client_fraction'] = st.slider(
                "Client Fraction per Round",
                min_value=0.1,
                max_value=1.0,
                value=default_config['client_fraction'],
                step=0.1,
                help="Fraction of clients participating in each round"
            )
        
        # Estimated training time
        estimated_time = config['num_clients'] * config['num_rounds'] * config['local_epochs'] * 5
        st.info(f"⏱️ Estimated training time: ~{estimated_time // 60} minutes on CPU")
    
    with tab2:
        st.subheader("Model Architecture")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config['latent_dim'] = st.selectbox(
                "Latent Dimension",
                options=[64, 128, 256, 512, 1024],
                index=[64, 128, 256, 512, 1024].index(default_config['latent_dim']),
                help="Dimension of compressed representation. Lower = more compression, less quality"
            )
            
            # Calculate compression ratio
            original_size = 64 * 64 * 64
            compression_ratio = original_size / config['latent_dim']
            
            st.metric("Compression Ratio", f"{compression_ratio:.0f}x")
        
        with col2:
            st.markdown("### Compression vs Quality")
            
            quality_map = {
                64: ("🔴 Extreme", "Very low quality, max compression"),
                128: ("🟠 High", "Low quality, high compression"),
                256: ("🟡 Balanced", "Moderate quality and compression"),
                512: ("🟢 Conservative", "Good quality, moderate compression"),
                1024: ("🔵 Minimal", "High quality, low compression")
            }
            
            emoji, desc = quality_map[config['latent_dim']]
            st.info(f"{emoji} **{desc}**")
            
            st.markdown(f"""
            - **Original size**: {original_size:,} values
            - **Compressed size**: {config['latent_dim']} values
            - **Compression**: {compression_ratio:.0f}:1
            """)
    
    with tab3:
        st.subheader("Data Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config['samples_per_client'] = st.number_input(
                "Samples per Client",
                min_value=5,
                max_value=100,
                value=default_config['samples_per_client'],
                step=5,
                help="Number of 3D volumes each client will train on"
            )
            
            total_samples = config['num_clients'] * config['samples_per_client']
            st.metric("Total Training Samples", total_samples)
        
        with col2:
            config['batch_size'] = st.selectbox(
                "Batch Size",
                options=[1, 2, 4, 8],
                index=[1, 2, 4, 8].index(default_config['batch_size']),
                help="Number of samples processed together. Lower = less memory usage"
            )
            
            # Data source
            use_real_data = st.checkbox("Use Real Medical Data", value=False)
            
            if use_real_data:
                st.warning("⚠️ Place NIfTI files (.nii, .nii.gz) in dataset/ folder")
                config['data_dir'] = "dataset"
            else:
                st.info("✅ Using synthetic brain-like volumes")
                config['data_dir'] = None
    
    with tab4:
        st.subheader("Training Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config['learning_rate'] = st.select_slider(
                "Learning Rate",
                options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
                value=default_config['learning_rate'],
                help="Step size for gradient descent. Higher = faster but less stable"
            )
            
            st.markdown(f"**Selected**: `{config['learning_rate']}`")
        
        with col2:
            config['device'] = st.radio(
                "Compute Device",
                options=["auto", "cpu", "cuda"],
                index=["auto", "cpu", "cuda"].index(default_config['device']),
                help="auto: Use GPU if available, otherwise CPU"
            )
            
            import torch
            if config['device'] == 'auto':
                actual_device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
                st.info(f"Will use: **{actual_device}**")
            elif config['device'] == 'cuda' and not torch.cuda.is_available():
                st.error("⚠️ CUDA not available! Will fall back to CPU")
    
    # Save configuration
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("💾 Save Configuration", use_container_width=True):
            os.makedirs("logs", exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            st.success("✅ Configuration saved!")
    
    with col2:
        if st.button("🔄 Reset to Defaults", use_container_width=True):
            if config_path.exists():
                os.remove(config_path)
            st.success("✅ Reset to defaults")
            st.rerun()
    
    with col3:
        st.markdown("")
    
    # Display current configuration
    st.markdown("---")
    st.subheader("📋 Current Configuration Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Federated Learning**")
        st.markdown(f"- Clients: {config['num_clients']}")
        st.markdown(f"- Rounds: {config['num_rounds']}")
        st.markdown(f"- Local Epochs: {config['local_epochs']}")
    
    with col2:
        st.markdown("**Model & Data**")
        st.markdown(f"- Latent Dim: {config['latent_dim']}")
        st.markdown(f"- Samples/Client: {config['samples_per_client']}")
        st.markdown(f"- Batch Size: {config['batch_size']}")
    
    with col3:
        st.markdown("**Training**")
        st.markdown(f"- Learning Rate: {config['learning_rate']}")
        st.markdown(f"- Device: {config['device']}")
        st.markdown(f"- Data: {'Real' if config.get('data_dir') else 'Synthetic'}")
    
    # Export configuration as command
    st.markdown("---")
    st.subheader("🖥️ Command Line Equivalent")
    
    cmd_parts = ["python train_federated.py"]
    cmd_parts.append(f"--num_clients {config['num_clients']}")
    cmd_parts.append(f"--num_rounds {config['num_rounds']}")
    cmd_parts.append(f"--local_epochs {config['local_epochs']}")
    cmd_parts.append(f"--latent_dim {config['latent_dim']}")
    cmd_parts.append(f"--samples_per_client {config['samples_per_client']}")
    cmd_parts.append(f"--batch_size {config['batch_size']}")
    cmd_parts.append(f"--learning_rate {config['learning_rate']}")
    cmd_parts.append(f"--device {config['device']}")
    
    command = " ".join(cmd_parts)
    st.code(command, language="bash")
    
    return config


if __name__ == "__main__":
    show()
