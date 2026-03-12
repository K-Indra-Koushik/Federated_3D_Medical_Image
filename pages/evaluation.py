"""
Evaluation Page - Test model and view compression quality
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
    st.header("🔬 Model Evaluation")
    st.markdown("Evaluate compression quality and view detailed metrics")
    
    # Check for trained model
    model_path = Path("saved_models/global_model_final.pt")
    summary_path = Path("logs/summary.json")
    
    if not model_path.exists():
        st.warning("⚠️ No trained model found. Please train a model first.")
        if st.button("Go to Training"):
            st.switch_page("pages/train.py")
        return
    
    # Load summary if available
    if summary_path.exists():
        with open(summary_path, 'r') as f:
            summary = json.load(f)
        metrics = summary.get('metrics', {})
    else:
        metrics = {}
    
    # Display metrics
    st.subheader("📊 Compression Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        mse = metrics.get('mse', 0)
        st.metric(
            "MSE (Loss)",
            f"{mse:.6f}",
            help="Mean Squared Error - Lower is better"
        )
    
    with col2:
        psnr = metrics.get('psnr', 0)
        st.metric(
            "PSNR",
            f"{psnr:.2f} dB",
            help="Peak Signal-to-Noise Ratio - Higher is better (>20 dB is good)"
        )
    
    with col3:
        ssim = metrics.get('ssim', 0)
        st.metric(
            "SSIM",
            f"{ssim:.4f}",
            help="Structural Similarity Index - Closer to 1.0 is better"
        )
    
    with col4:
        compression = metrics.get('compression_ratio', 1024)
        st.metric(
            "Compression",
            f"{compression:.0f}x",
            help="Compression ratio - How much smaller the image becomes"
        )
    
    # Quality assessment
    st.markdown("---")
    st.subheader("🎯 Quality Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # PSNR assessment
        st.markdown("### PSNR Quality Rating")
        
        if psnr >= 30:
            st.success("🌟 Excellent (≥30 dB) - Very high quality")
        elif psnr >= 25:
            st.info("✅ Good (25-30 dB) - Acceptable for most uses")
        elif psnr >= 20:
            st.warning("⚠️ Fair (20-25 dB) - Noticeable artifacts")
        else:
            st.error("❌ Poor (<20 dB) - Significant quality loss")
        
        # Progress bar for PSNR
        psnr_normalized = min(psnr / 40, 1.0)  # Normalize to 0-1 (40 dB max)
        st.progress(psnr_normalized, text=f"PSNR: {psnr:.2f} dB / 40 dB")
    
    with col2:
        # SSIM assessment
        st.markdown("### SSIM Quality Rating")
        
        if ssim >= 0.9:
            st.success("🌟 Excellent (≥0.9) - Nearly identical")
        elif ssim >= 0.8:
            st.info("✅ Good (0.8-0.9) - High similarity")
        elif ssim >= 0.7:
            st.warning("⚠️ Fair (0.7-0.8) - Moderate similarity")
        else:
            st.error("❌ Poor (<0.7) - Low similarity")
        
        # Progress bar for SSIM
        st.progress(ssim, text=f"SSIM: {ssim:.4f} / 1.0")
    
    # Compression analysis
    st.markdown("---")
    st.subheader("🗜️ Compression Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Original Size")
        original_voxels = 64 * 64 * 64
        original_mb = (original_voxels * 4) / (1024 * 1024)  # 4 bytes per float
        st.metric("Voxels", f"{original_voxels:,}")
        st.metric("Size (approx)", f"{original_mb:.2f} MB")
    
    with col2:
        st.markdown("### Compressed Size")
        latent_dim = int(original_voxels / compression)
        compressed_kb = (latent_dim * 4) / 1024  # 4 bytes per float
        st.metric("Values", f"{latent_dim:,}")
        st.metric("Size (approx)", f"{compressed_kb:.2f} KB")
    
    with col3:
        st.markdown("### Savings")
        savings_percent = (1 - 1/compression) * 100
        st.metric("Ratio", f"{compression:.0f}:1")
        st.metric("Space Saved", f"{savings_percent:.1f}%")
    
    # Visualizations
    st.markdown("---")
    st.subheader("🖼️ Visual Comparison")
    
    # Check for quality analysis image
    quality_img_path = Path("logs/quality_analysis.png")
    comparison_img_path = Path("logs/comparison.png")
    
    if quality_img_path.exists():
        st.markdown("### Compression Quality Analysis")
        img = Image.open(quality_img_path)
        st.image(img, use_column_width=True)
        
        # Explanation
        with st.expander("📖 How to Read This Visualization"):
            st.markdown("""
            **Three Columns:**
            - **Left**: Original 3D brain slices at different depths
            - **Middle**: Reconstructed images after compression
            - **Right**: Difference maps showing where errors occur
            
            **Difference Map Colors:**
            - 🖤 **Black (0.0)**: Perfect match, no reconstruction error
            - 🔴 **Red (0.1-0.2)**: Minor differences, acceptable quality  
            - 🟠 **Orange (0.2-0.3)**: Moderate differences, visible artifacts
            - 🟡 **Yellow (0.3-0.5)**: High differences, significant quality loss
            
            **What to Look For:**
            - Most areas should be black or dark red (good reconstruction)
            - Edges often show more error (orange/yellow) - this is normal
            - Large yellow regions indicate areas where compression struggles
            """)
    
    if comparison_img_path.exists():
        st.markdown("---")
        st.markdown("### Side-by-Side Comparison")
        img = Image.open(comparison_img_path)
        st.image(img, use_column_width=True)
        
        st.caption("Top row: Original images | Bottom row: Reconstructed images")
    
    if not quality_img_path.exists() and not comparison_img_path.exists():
        st.info("ℹ️ Visual comparisons will appear here after evaluation completes")
    
    # Interactive evaluation
    st.markdown("---")
    st.subheader("🧪 Test Compression on New Sample")
    
    if st.button("🔄 Generate New Test Sample", type="primary"):
        run_live_evaluation()
    
    # Model information
    st.markdown("---")
    st.subheader("🤖 Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Architecture")
        st.markdown("""
        **3D Convolutional Autoencoder**
        
        **Encoder:**
        - 4x Conv3D layers + BatchNorm + ReLU
        - Progressive downsampling: 64³ → 4³
        - Fully connected to latent vector
        
        **Decoder:**
        - Fully connected from latent vector
        - 4x ConvTranspose3D layers + BatchNorm + ReLU
        - Progressive upsampling: 4³ → 64³
        - Sigmoid activation (output)
        """)
    
    with col2:
        st.markdown("### Training Details")
        
        config_path = Path("logs/config.json")
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            st.markdown(f"""
            **Configuration:**
            - Latent Dimension: {config.get('latent_dim', 'N/A')}
            - Clients Trained: {config.get('num_clients', 'N/A')}
            - Federated Rounds: {config.get('num_rounds', 'N/A')}
            - Learning Rate: {config.get('learning_rate', 'N/A')}
            - Device: {config.get('device', 'N/A')}
            """)
        else:
            st.info("Configuration details not available")
    
    # Performance comparison
    st.markdown("---")
    st.subheader("📊 Performance Comparison")
    
    # Compare with baseline
    st.markdown("### Compression-Quality Trade-off")
    
    # Create comparison chart
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Typical values for different compression methods
    methods = ['JPEG2000\n(10x)', 'H.265\n(50x)', 'Your Model\n(1024x)', 'Raw Data\n(1x)']
    compressions = [10, 50, compression, 1]
    qualities = [0.98, 0.92, ssim, 1.0]  # Estimated SSIM values
    
    colors = ['green', 'blue', 'red', 'gray']
    bars = ax.bar(methods, qualities, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add compression ratio labels
    for i, (bar, comp) in enumerate(zip(bars, compressions)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{comp:.0f}x\nSSIM: {qualities[i]:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Quality (SSIM)', fontsize=12, fontweight='bold')
    ax.set_title('Compression vs Quality Trade-off', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    st.pyplot(fig)
    plt.close()
    
    st.caption("⚠️ Note: JPEG2000 and H.265 values are typical estimates for comparison")


def run_live_evaluation():
    """Generate and evaluate a new test sample"""
    
    with st.spinner("Generating test sample and evaluating..."):
        try:
            from models.autoencoder_3d import get_model
            from preprocessing.data_loader import generate_synthetic_brain_volume
            from evaluation.metrics import calculate_psnr, calculate_ssim, calculate_mse
            import torch
            
            # Load model
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = get_model(latent_dim=256, device=device)
            model.load_state_dict(torch.load("saved_models/global_model_final.pt", map_location=device))
            model.eval()
            
            # Generate synthetic volume
            volume = generate_synthetic_brain_volume((64, 64, 64))
            volume_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).float().to(device)
            
            # Compress and reconstruct
            with torch.no_grad():
                reconstructed = model(volume_tensor)
            
            # Calculate metrics
            mse = calculate_mse(volume_tensor, reconstructed)
            psnr_val = calculate_psnr(volume_tensor, reconstructed)
            ssim_val = calculate_ssim(volume_tensor, reconstructed)
            
            # Display results
            st.success("✅ Evaluation complete!")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("MSE", f"{mse:.6f}")
            with col2:
                st.metric("PSNR", f"{psnr_val:.2f} dB")
            with col3:
                st.metric("SSIM", f"{ssim_val:.4f}")
            
            # Show slices
            st.markdown("### Sample Comparison")
            
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            
            slices = [16, 32, 48]
            
            for idx, slice_idx in enumerate(slices):
                # Original
                axes[0, idx].imshow(volume[slice_idx], cmap='gray', vmin=0, vmax=1)
                axes[0, idx].set_title(f'Original - Slice {slice_idx}')
                axes[0, idx].axis('off')
                
                # Reconstructed
                recon_np = reconstructed[0, 0].cpu().numpy()
                axes[1, idx].imshow(recon_np[slice_idx], cmap='gray', vmin=0, vmax=1)
                axes[1, idx].set_title(f'Reconstructed - Slice {slice_idx}')
                axes[1, idx].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
        except Exception as e:
            st.error(f"❌ Evaluation failed: {str(e)}")
            st.exception(e)


if __name__ == "__main__":
    show()
