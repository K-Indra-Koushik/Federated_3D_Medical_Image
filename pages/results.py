"""
Results Page - View training results and visualizations
"""

import streamlit as st
import json
import os
import sys
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))


def show():
    st.header("📈 Training Results")
    st.markdown("View training progress, loss curves, and model performance")
    
    # Check for training history
    history_path = Path("saved_models/training_history.json")
    model_path = Path("saved_models/global_model_final.pt")
    
    if not history_path.exists():
        st.warning("⚠️ No training results found. Please train a model first.")
        if st.button("Go to Training"):
            st.switch_page("pages/train.py")
        return
    
    # Load training history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Summary metrics
    st.subheader("📊 Training Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Rounds", len(history))
    
    with col2:
        initial_loss = history[0]['avg_loss']
        final_loss = history[-1]['avg_loss']
        st.metric("Initial Loss", f"{initial_loss:.6f}")
    
    with col3:
        st.metric("Final Loss", f"{final_loss:.6f}", delta=f"-{initial_loss - final_loss:.6f}")
    
    with col4:
        improvement = (1 - final_loss / initial_loss) * 100
        st.metric("Improvement", f"{improvement:.1f}%", delta=f"{improvement:.1f}%")
    
    st.markdown("---")
    
    # Training curve
    st.subheader("📉 Training Loss Curve")
    
    rounds = [h['round'] for h in history]
    losses = [h['avg_loss'] for h in history]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.plot(rounds, losses, 'b-', linewidth=2.5, marker='o', markersize=8, label='Average Loss')
    ax.fill_between(rounds, losses, alpha=0.3)
    
    ax.set_xlabel('Federated Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Reconstruction Loss (MSE)', fontsize=14, fontweight='bold')
    ax.set_title('Federated Learning Training Progress', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12)
    
    # Add annotations
    ax.annotate(f'Start: {initial_loss:.4f}', 
                xy=(rounds[0], losses[0]), 
                xytext=(rounds[0] + 1, losses[0] + 0.02),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=10, color='red')
    
    ax.annotate(f'End: {final_loss:.4f}', 
                xy=(rounds[-1], losses[-1]), 
                xytext=(rounds[-1] - 2, losses[-1] - 0.02),
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                fontsize=10, color='green')
    
    st.pyplot(fig)
    plt.close()
    
    # Detailed metrics
    st.markdown("---")
    st.subheader("📋 Round-by-Round Details")
    
    # Create a table
    import pandas as pd
    
    df_data = []
    for h in history:
        df_data.append({
            'Round': h['round'],
            'Avg Loss': f"{h['avg_loss']:.6f}",
            'Num Clients': h['num_clients'],
            'Total Samples': h['total_samples']
        })
    
    df = pd.DataFrame(df_data)
    st.dataframe(df, use_container_width=True, height=400)
    
    # Download results
    st.markdown("---")
    st.subheader("💾 Export Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Download history as JSON
        history_json = json.dumps(history, indent=2)
        st.download_button(
            label="📥 Download History (JSON)",
            data=history_json,
            file_name="training_history.json",
            mime="application/json"
        )
    
    with col2:
        # Download as CSV
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Table (CSV)",
            data=csv,
            file_name="training_results.csv",
            mime="text/csv"
        )
    
    with col3:
        if model_path.exists():
            st.success("✅ Model Available")
            st.caption("Located at: saved_models/")
        else:
            st.warning("⚠️ Model file not found")
    
    # Visualizations
    st.markdown("---")
    st.subheader("🖼️ Generated Visualizations")
    
    # Check for visualization files
    viz_files = {
        "Training Curve": "logs/training_curve.png",
        "Comparison": "logs/comparison.png",
        "Quality Analysis": "logs/quality_analysis.png",
        "Demo Comparison": "logs/demo_comparison.png"
    }
    
    found_viz = False
    
    tabs = []
    tab_names = []
    
    for name, path in viz_files.items():
        if Path(path).exists():
            tab_names.append(name)
            found_viz = True
    
    if found_viz:
        tabs = st.tabs(tab_names)
        
        for idx, name in enumerate(tab_names):
            with tabs[idx]:
                img_path = viz_files[name]
                img = Image.open(img_path)
                st.image(img, use_column_width=True)
                
                col1, col2 = st.columns([3, 1])
                with col2:
                    with open(img_path, "rb") as file:
                        st.download_button(
                            label="📥 Download Image",
                            data=file,
                            file_name=Path(img_path).name,
                            mime="image/png"
                        )
    else:
        st.info("ℹ️ No visualizations found. They are generated after training completes.")
    
    # Loss statistics
    st.markdown("---")
    st.subheader("📊 Loss Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Loss distribution
        fig, ax = plt.subplots(figsize=(8, 4))
        
        ax.hist(losses, bins=15, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(losses), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(losses):.4f}')
        ax.axvline(np.median(losses), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(losses):.4f}')
        
        ax.set_xlabel('Loss Value', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Loss Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
    
    with col2:
        # Statistics table
        stats = {
            "Metric": ["Mean", "Median", "Std Dev", "Min", "Max", "Range"],
            "Value": [
                f"{np.mean(losses):.6f}",
                f"{np.median(losses):.6f}",
                f"{np.std(losses):.6f}",
                f"{np.min(losses):.6f}",
                f"{np.max(losses):.6f}",
                f"{np.max(losses) - np.min(losses):.6f}"
            ]
        }
        
        st.markdown("### Loss Statistics")
        st.table(pd.DataFrame(stats))
    
    # Configuration used
    st.markdown("---")
    st.subheader("⚙️ Training Configuration")
    
    config_path = Path("logs/config.json")
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Federated Settings**")
            st.json({k: v for k, v in config.items() if k in ['num_clients', 'num_rounds', 'local_epochs', 'client_fraction']})
        
        with col2:
            st.markdown("**Model Settings**")
            st.json({k: v for k, v in config.items() if k in ['latent_dim', 'batch_size']})
        
        with col3:
            st.markdown("**Training Settings**")
            st.json({k: v for k, v in config.items() if k in ['learning_rate', 'device', 'samples_per_client']})
    else:
        st.info("ℹ️ Configuration file not found")


if __name__ == "__main__":
    show()
