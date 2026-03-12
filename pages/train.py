"""
Training Page - Start and monitor federated learning
"""

import streamlit as st
import json
import os
import sys
import torch
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))


def show():
    st.header("🚀 Train Federated Learning Model")
    st.markdown("Start training and monitor progress in real-time")
    
    # Check if configuration exists
    config_path = Path("logs/config.json")
    
    if not config_path.exists():
        st.warning("⚠️ No configuration found. Please go to Configuration page first.")
        if st.button("Go to Configuration"):
            st.switch_page("pages/configuration.py")
        return
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Display configuration summary
    st.subheader("📋 Training Configuration")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Clients", config.get('num_clients', 5))
    with col2:
        st.metric("Rounds", config.get('num_rounds', 15))
    with col3:
        st.metric("Latent Dim", config.get('latent_dim', 256))
    with col4:
        compression = (64*64*64) / config.get('latent_dim', 256)
        st.metric("Compression", f"{compression:.0f}x")
    
    st.markdown("---")
    
    # Training controls
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        if st.button("▶️ Start Training", type="primary", use_container_width=True):
            st.session_state.training = True
            run_training(config)
    
    with col2:
        if st.button("🔄 Quick Demo (5 rounds)", use_container_width=True):
            config['num_rounds'] = 5
            config['num_clients'] = 3
            config['samples_per_client'] = 10
            st.session_state.training = True
            run_training(config)
    
    with col3:
        if st.button("🛑 Stop"):
            st.session_state.training = False
            st.warning("⚠️ Training stopped (feature not fully implemented)")
    
    st.markdown("---")
    
    # Check for existing training
    history_path = Path("saved_models/training_history.json")
    
    if history_path.exists():
        st.subheader("📊 Last Training Session")
        
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        if len(history) > 0:
            # Plot training curve
            fig, ax = plt.subplots(figsize=(10, 4))
            
            rounds = [h['round'] for h in history]
            losses = [h['avg_loss'] for h in history]
            
            ax.plot(rounds, losses, 'b-', linewidth=2, marker='o', markersize=6)
            ax.set_xlabel('Federated Round', fontsize=12)
            ax.set_ylabel('Average Loss', fontsize=12)
            ax.set_title('Training Progress', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            plt.close()
            
            # Show metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Initial Loss", f"{history[0]['avg_loss']:.6f}")
            with col2:
                st.metric("Final Loss", f"{history[-1]['avg_loss']:.6f}")
            with col3:
                improvement = (1 - history[-1]['avg_loss'] / history[0]['avg_loss']) * 100
                st.metric("Improvement", f"{improvement:.1f}%", delta=f"{improvement:.1f}%")
            
            # Show detailed history
            with st.expander("📜 View Detailed History"):
                st.json(history)
    else:
        st.info("ℹ️ No training history found. Start training to see progress.")
    
    # System monitor
    st.markdown("---")
    st.subheader("💻 System Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
        st.metric("Device", device)
    
    with col2:
        if torch.cuda.is_available():
            memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            st.metric("GPU Memory", f"{memory:.1f} GB")
        else:
            st.metric("CPU Cores", os.cpu_count())
    
    with col3:
        model_exists = Path("saved_models/global_model_final.pt").exists()
        status = "✅ Available" if model_exists else "❌ Not Found"
        st.metric("Trained Model", status)
    
    with col4:
        if history_path.exists():
            with open(history_path, 'r') as f:
                history = json.load(f)
                rounds_completed = len(history)
        else:
            rounds_completed = 0
        st.metric("Rounds Completed", rounds_completed)


def run_training(config):
    """Run federated learning training with progress updates"""
    
    st.info("🚀 Starting federated learning training...")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Import required modules
        from models.autoencoder_3d import get_model
        from preprocessing.data_loader import create_federated_dataloaders
        from federated.client import create_federated_clients
        from federated.aggregation import FederatedAggregator
        from federated.server_simulator import FederatedServer
        
        # Setup device
        if config.get('device') == 'auto':
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(config.get('device', 'cpu'))
        
        status_text.text(f"Using device: {device}")
        time.sleep(0.5)
        
        # Create model
        status_text.text("Creating global model...")
        progress_bar.progress(10)
        
        global_model = get_model(
            in_channels=1,
            latent_dim=config.get('latent_dim', 256),
            device=device
        )
        
        # Create data
        status_text.text("Generating federated datasets...")
        progress_bar.progress(20)
        
        dataloaders = create_federated_dataloaders(
            num_clients=config.get('num_clients', 5),
            samples_per_client=config.get('samples_per_client', 20),
            target_shape=(64, 64, 64),
            batch_size=config.get('batch_size', 2),
            data_dir=config.get('data_dir')
        )
        
        # Create clients
        status_text.text("Creating federated clients...")
        progress_bar.progress(30)
        
        clients = create_federated_clients(global_model, dataloaders, device)
        
        # Create aggregator and server
        status_text.text("Initializing federated server...")
        progress_bar.progress(40)
        
        aggregator = FederatedAggregator(aggregation_method='fedavg')
        server = FederatedServer(global_model, clients, aggregator, device)
        
        # Training
        status_text.text("Training federated model...")
        progress_bar.progress(50)
        
        num_rounds = config.get('num_rounds', 15)
        
        # Create a placeholder for round updates
        round_placeholder = st.empty()
        
        for round_num in range(1, num_rounds + 1):
            round_placeholder.markdown(f"### Round {round_num}/{num_rounds}")
            
            # Train one round
            server.train_round(
                round_num=round_num,
                local_epochs=config.get('local_epochs', 2),
                learning_rate=config.get('learning_rate', 0.001),
                client_fraction=config.get('client_fraction', 1.0)
            )
            
            # Update progress
            progress = 50 + int((round_num / num_rounds) * 50)
            progress_bar.progress(progress)
        
        # Save model
        status_text.text("Saving model...")
        os.makedirs("saved_models", exist_ok=True)
        server.save_model("saved_models/global_model_final.pt")
        server.save_history("saved_models/training_history.json")
        
        progress_bar.progress(100)
        status_text.text("")
        
        st.success("✅ Training completed successfully!")
        st.balloons()
        
        # Show final metrics
        st.subheader("🎉 Training Complete!")
        
        history = server.round_history
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Rounds Completed", num_rounds)
        with col2:
            st.metric("Final Loss", f"{history[-1]['avg_loss']:.6f}")
        with col3:
            improvement = (1 - history[-1]['avg_loss'] / history[0]['avg_loss']) * 100
            st.metric("Improvement", f"{improvement:.1f}%")
        
        st.info("💡 Go to **Results** or **Evaluation** page to view detailed analysis")
        
    except Exception as e:
        st.error(f"❌ Training failed: {str(e)}")
        st.exception(e)


if __name__ == "__main__":
    show()
