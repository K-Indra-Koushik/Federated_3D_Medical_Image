"""
Documentation Page - User guide and help
"""

import streamlit as st


def show():
    st.header("📚 Documentation")
    st.markdown("Comprehensive guide to federated learning medical image compression")
    
    # Table of contents
    st.markdown("### 📑 Table of Contents")
    
    toc = st.radio(
        "Select a topic:",
        [
            "🏠 Overview",
            "🚀 Quick Start",
            "⚙️ Configuration Guide",
            "📊 Understanding Metrics",
            "🔬 Model Architecture",
            "💡 Tips & Best Practices",
            "❓ FAQ",
            "🐛 Troubleshooting"
        ]
    )
    
    st.markdown("---")
    
    if toc == "🏠 Overview":
        show_overview()
    elif toc == "🚀 Quick Start":
        show_quick_start()
    elif toc == "⚙️ Configuration Guide":
        show_configuration_guide()
    elif toc == "📊 Understanding Metrics":
        show_metrics_guide()
    elif toc == "🔬 Model Architecture":
        show_architecture()
    elif toc == "💡 Tips & Best Practices":
        show_best_practices()
    elif toc == "❓ FAQ":
        show_faq()
    elif toc == "🐛 Troubleshooting":
        show_troubleshooting()


def show_overview():
    st.subheader("🏠 Project Overview")
    
    st.markdown("""
    ## What is This Project?
    
    This is a **Federated Learning** system for **3D Medical Image Compression** that runs entirely on your local machine.
    
    ### 🎯 Key Features
    
    - **Privacy-Preserving**: Train models across multiple "hospitals" without sharing raw patient data
    - **3D Compression**: Compress MRI/CT scans up to 1024x while preserving structure
    - **Local Simulation**: Complete federated system running on a single computer
    - **Interactive Dashboard**: Easy-to-use web interface
    
    ### 🏗️ How It Works
    
    ```
    1. Multiple clients (simulated hospitals) have private medical image data
    2. Each client trains a compression model locally
    3. Only model weights are shared with central server
    4. Server aggregates weights using FedAvg algorithm
    5. Updated global model distributed back to clients
    6. Process repeats for multiple rounds
    ```
    
    ### 🧠 The Model
    
    - **Architecture**: 3D Convolutional Autoencoder
    - **Input**: 64×64×64 voxel brain MRI
    - **Output**: Reconstructed 64×64×64 image
    - **Compression**: Via latent bottleneck (default 256 dimensions)
    
    ### 📊 Evaluation Metrics
    
    - **MSE**: Mean Squared Error (lower is better)
    - **PSNR**: Peak Signal-to-Noise Ratio (higher is better, >20 dB acceptable)
    - **SSIM**: Structural Similarity Index (closer to 1.0 is better)
    - **Compression Ratio**: How much smaller the data becomes
    
    ### 🎓 Use Cases
    
    1. **Research**: Study federated learning algorithms
    2. **Education**: Learn about FL and medical AI
    3. **Storage**: Archive medical images with extreme compression
    4. **Privacy**: Train on distributed data without sharing
    """)


def show_quick_start():
    st.subheader("🚀 Quick Start Guide")
    
    st.markdown("""
    ## Get Started in 3 Easy Steps
    
    ### Step 1: Configure Training
    
    1. Go to **⚙️ Configuration** page
    2. Adjust parameters (or keep defaults):
       - Number of clients: 5
       - Federated rounds: 15
       - Latent dimension: 256 (1024x compression)
    3. Click **💾 Save Configuration**
    
    **Recommendation for first run:** Use defaults for balanced performance
    
    ---
    
    ### Step 2: Start Training
    
    1. Go to **🚀 Train Model** page
    2. Review configuration summary
    3. Click **▶️ Start Training** or **🔄 Quick Demo (5 rounds)**
    4. Wait for training to complete (~15-20 min for full, ~3 min for demo)
    
    **What to expect:**
    - Progress bar showing completion
    - Round-by-round updates
    - Final metrics displayed
    
    ---
    
    ### Step 3: View Results
    
    1. Go to **📈 Results** page
    2. View training loss curve
    3. Check improvement percentage
    4. Download visualizations
    
    **Then explore:**
    - **🔬 Evaluation**: See compression quality
    - View original vs reconstructed images
    - Understand where compression artifacts occur
    
    ---
    
    ## Quick Commands
    
    **Quick Demo (5 rounds, 3 clients):**
    ```bash
    python demo.py
    ```
    
    **Full Training (defaults):**
    ```bash
    python train_federated.py
    ```
    
    **Launch Dashboard:**
    ```bash
    streamlit run app.py
    ```
    
    ---
    
    ## Expected Results
    
    After training with defaults, you should see:
    - **Final Loss**: ~0.015-0.020
    - **PSNR**: 19-22 dB
    - **SSIM**: 0.65-0.75
    - **Compression**: 1024x
    
    These results demonstrate successful compression with acceptable quality for extreme compression ratio.
    """)


def show_configuration_guide():
    st.subheader("⚙️ Configuration Guide")
    
    st.markdown("""
    ## Understanding Configuration Parameters
    
    ### 🏥 Federated Learning Settings
    
    #### Number of Clients
    - **Range**: 1-20
    - **Default**: 5
    - **What it does**: Simulates number of hospitals
    - **Impact**: More clients = more diverse training, longer rounds
    - **Recommendation**: 3-10 for local simulation
    
    #### Federated Rounds
    - **Range**: 1-50
    - **Default**: 15
    - **What it does**: Communication cycles between clients and server
    - **Impact**: More rounds = better convergence, longer training
    - **Recommendation**: 15-20 for good results
    
    #### Local Epochs
    - **Range**: 1-10
    - **Default**: 2
    - **What it does**: Training iterations per client per round
    - **Impact**: More epochs = better local training, possible overfitting
    - **Recommendation**: 1-3 for balanced training
    
    #### Client Fraction
    - **Range**: 0.1-1.0
    - **Default**: 1.0
    - **What it does**: Percentage of clients participating each round
    - **Impact**: < 1.0 simulates partial participation
    - **Recommendation**: 1.0 for small simulations
    
    ---
    
    ### 🧠 Model Settings
    
    #### Latent Dimension
    - **Options**: 64, 128, 256, 512, 1024
    - **Default**: 256
    - **What it does**: Size of compressed representation
    - **Impact**: 
      - 64: 4096x compression, very low quality
      - 128: 2048x compression, low quality
      - 256: 1024x compression, moderate quality ⭐
      - 512: 512x compression, good quality
      - 1024: 256x compression, excellent quality
    - **Recommendation**: 256 for balanced, 512 for higher quality
    
    ---
    
    ### 📊 Data Settings
    
    #### Samples per Client
    - **Range**: 5-100
    - **Default**: 20
    - **What it does**: Number of 3D volumes per client
    - **Impact**: More samples = better training, more memory
    - **Recommendation**: 15-30 for synthetic data
    
    #### Batch Size
    - **Options**: 1, 2, 4, 8
    - **Default**: 2
    - **What it does**: Samples processed simultaneously
    - **Impact**: 
      - Higher = faster training, more memory
      - Lower = less memory, slower training
    - **Recommendation**: 2 for CPU, 4-8 for GPU
    
    #### Data Source
    - **Synthetic**: Auto-generated brain-like volumes (default)
    - **Real**: Load NIfTI files from dataset/ folder
    - **Recommendation**: Synthetic for testing, real for production
    
    ---
    
    ### ⚡ Training Settings
    
    #### Learning Rate
    - **Options**: 0.0001, 0.0005, 0.001, 0.005, 0.01
    - **Default**: 0.001
    - **What it does**: Step size for weight updates
    - **Impact**:
      - Too high: Unstable training, divergence
      - Too low: Slow convergence
    - **Recommendation**: 0.001 is well-tested
    
    #### Device
    - **Options**: auto, cpu, cuda
    - **Default**: auto
    - **What it does**: Computing hardware
    - **Impact**: GPU 5-10x faster than CPU
    - **Recommendation**: auto (uses GPU if available)
    
    ---
    
    ## Preset Configurations
    
    ### 🚀 Quick Test (Fast)
    ```
    Clients: 3
    Rounds: 5
    Latent Dim: 128
    Samples/Client: 10
    Time: ~2-3 minutes
    ```
    
    ### ⚡ Balanced (Default)
    ```
    Clients: 5
    Rounds: 15
    Latent Dim: 256
    Samples/Client: 20
    Time: ~15-20 minutes
    ```
    
    ### 🎯 High Quality
    ```
    Clients: 5
    Rounds: 25
    Latent Dim: 512
    Samples/Client: 30
    Time: ~40-50 minutes
    ```
    
    ### 🔬 Research (Many Clients)
    ```
    Clients: 10
    Rounds: 20
    Latent Dim: 256
    Samples/Client: 20
    Time: ~30-40 minutes
    ```
    """)


def show_metrics_guide():
    st.subheader("📊 Understanding Metrics")
    
    st.markdown("""
    ## Evaluation Metrics Explained
    
    ### 📉 MSE (Mean Squared Error)
    
    **What it measures:** Average squared difference between original and reconstructed pixels
    
    **Formula:** `MSE = mean((original - reconstructed)²)`
    
    **Range:** 0 (perfect) to 1 (completely wrong)
    
    **Interpretation:**
    - < 0.01: Excellent reconstruction
    - 0.01-0.02: Good reconstruction ⭐ (typical for high compression)
    - 0.02-0.05: Fair reconstruction
    - > 0.05: Poor reconstruction
    
    **Your target:** < 0.025 for 1024x compression
    
    ---
    
    ### 📶 PSNR (Peak Signal-to-Noise Ratio)
    
    **What it measures:** Ratio between maximum signal and reconstruction error (in decibels)
    
    **Formula:** `PSNR = 10 × log₁₀(MAX² / MSE)`
    
    **Range:** 0 dB (worst) to ∞ (perfect, typically max ~50 dB)
    
    **Interpretation:**
    - > 40 dB: Excellent - Nearly imperceptible differences
    - 30-40 dB: Good - Minor visible differences
    - 25-30 dB: Fair - Noticeable but acceptable ⭐
    - 20-25 dB: Poor - Visible artifacts
    - < 20 dB: Very Poor - Significant quality loss
    
    **Your target:** 20-25 dB for 1024x compression
    
    **Clinical context:** 
    - Diagnosis requires: > 35 dB
    - Archival acceptable: > 20 dB
   - Preview quality: > 15 dB
    
    ---
    
    ### 🔲 SSIM (Structural Similarity Index)
    
    **What it measures:** Perceptual similarity between images (how similar they "look")
    
    **Range:** 0 (completely different) to 1 (identical)
    
    **Considers:**
    - Luminance (brightness)
    - Contrast
    - Structure
    
    **Interpretation:**
    - > 0.95: Excellent - Visually identical
    - 0.85-0.95: Good - Minor differences
    - 0.70-0.85: Fair - Visible but acceptable ⭐
    - 0.50-0.70: Poor - Noticeable differences
    - < 0.50: Very Poor - Significant distortion
    
    **Your target:** 0.70-0.80 for 1024x compression
    
    **Why it matters:** SSIM correlates better with human perception than MSE/PSNR
    
    ---
    
    ### 🗜️ Compression Ratio
    
    **What it measures:** How much smaller the compressed data is
    
    **Formula:** `Ratio = Original Size / Compressed Size`
    
    **Example:**
    - Original: 64×64×64 = 262,144 values
    - Compressed (latent_dim=256): 256 values
    - Ratio: 262,144 / 256 = 1024x
    
    **Storage savings:**
    ```
    1024x compression:
    - 1 volume: 2 MB → 2 KB
    - 1000 volumes: 2 GB → 2 MB
    - 1 million volumes: 2 TB → 2 GB
    ```
    
    **Trade-off:** Higher compression = Lower quality
    
    ---
    
    ## Quality vs Compression Trade-off
    
    | Latent Dim | Compression | Expected PSNR | Expected SSIM | Use Case |
    |------------|-------------|---------------|---------------|----------|
    | 1024 | 256x | ~28 dB | ~0.88 | Diagnosis |
    | 512 | 512x | ~24 dB | ~0.80 | Clinical review |
    | 256 | 1024x | ~20 dB | ~0.72 | Archival ⭐ |
    | 128 | 2048x | ~17 dB | ~0.62 | Preview |
    | 64 | 4096x | ~14 dB | ~0.50 | Extreme compression |
    
    ---
    
    ## Reading the Quality Analysis Visualization
    
    ### Difference Map Colors
    
    - **Black (0.0-0.05)**: ✅ Perfect/Excellent - No visible error
    - **Dark Red (0.05-0.15)**: ✅ Good - Minor error
    - **Red (0.15-0.25)**: ⚠️ Moderate - Visible but acceptable
    - **Orange (0.25-0.35)**: ⚠️ Significant - Clear artifacts
    - **Yellow (0.35-0.45)**: ❌ High - Major distortion
    - **White (0.45-0.50)**: ❌ Severe - Unusable
    
    ### What to Look For
    
    1. **Core regions** (brain interior): Should be mostly black/dark red
    2. **Edges** (brain boundaries): Orange is acceptable, yellow is concerning
    3. **Small structures**: More prone to error (yellow spots normal)
    4. **Overall**: 80%+ should be black/red for good quality
    """)


def show_architecture():
    st.subheader("🔬 Model Architecture")
    
    st.markdown("""
    ## 3D Convolutional Autoencoder
    
    ### Overview
    
    The model consists of two main components:
    1. **Encoder**: Compresses 3D volume to latent vector
    2. **Decoder**: Reconstructs 3D volume from latent vector
    
    ---
    
    ### Encoder Architecture
    
    ```
    Input: (Batch, 1, 64, 64, 64)  # Single-channel 3D volume
    
    ↓ Conv3D(out=32, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(32)
    ↓ ReLU()
    → (Batch, 32, 32, 32, 32)
    
    ↓ Conv3D(out=64, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(64)
    ↓ ReLU()
    → (Batch, 64, 16, 16, 16)
    
    ↓ Conv3D(out=128, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(128)
    ↓ ReLU()
    → (Batch, 128, 8, 8, 8)
    
    ↓ Conv3D(out=256, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(256)
    ↓ ReLU()
    → (Batch, 256, 4, 4, 4)
    
    ↓ Flatten()
    → (Batch, 16384)  # 256 × 4 × 4 × 4
    
    ↓ Linear(16384 → latent_dim)
    → (Batch, 256)  # Compressed latent vector
    ```
    
    ---
    
    ### Decoder Architecture
    
    ```
    Input: (Batch, 256)  # Latent vector
    
    ↓ Linear(256 → 16384)
    ↓ Reshape(-1, 256, 4, 4, 4)
    → (Batch, 256, 4, 4, 4)
    
    ↓ ConvTranspose3D(out=128, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(128)
    ↓ ReLU()
    → (Batch, 128, 8, 8, 8)
    
    ↓ ConvTranspose3D(out=64, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(64)
    ↓ ReLU()
    → (Batch, 64, 16, 16, 16)
    
    ↓ ConvTranspose3D(out=32, kernel=4, stride=2, padding=1)
    ↓ BatchNorm3D(32)
    ↓ ReLU()
    → (Batch, 32, 32, 32, 32)
    
    ↓ ConvTranspose3D(out=1, kernel=4, stride=2, padding=1)
    ↓ Sigmoid()  # Output in range [0, 1]
    → (Batch, 1, 64, 64, 64)  # Reconstructed volume
    ```
    
    ---
    
    ### Model Statistics
    
    **Total Parameters:** ~13.9 million
    - Encoder: ~7.1M parameters
    - Decoder: ~6.8M parameters
    
    **Model Size:** ~53 MB (FP32)
    
    **Memory Requirements:**
    - Training: ~2-4 GB (batch_size=2, GPU)
    - Inference: ~500 MB
    
    **Computation:**
    - Forward pass: ~20-30ms (GPU), ~200-300ms (CPU)
    - Training iteration: ~500ms (GPU), ~5s (CPU)
    
    ---
    
    ### Design Choices
    
    #### Why 3D Convolutions?
    - Captures spatial relationships in all dimensions
    - Preserves anatomical context
    - Better than 2D slice-by-slice processing
    
    #### Why BatchNorm?
    - Stabilizes training
    - Allows higher learning rates
    - Reduces internal covariate shift
    
    #### Why ReLU Activation?
    - Fast computation
    - Prevents vanishing gradients
    - Well-suited for deep networks
    
    #### Why Sigmoid Output?
    - Ensures output in [0, 1] range
    - Matches normalized input
    - Interpretable intensity values
    
    #### Why Latent Bottleneck?
    - Forces compression
    - Learns meaningful representations
    - Removes redundancy
    
    ---
    
    ### Federated Learning Integration
    
    **What Gets Shared:**
    - Model weights (parameters)
    - Gradient updates (optional)
    
    **What Stays Private:**
    - Raw medical images
    - Patient data
    - Local training details
    
    **Aggregation (FedAvg):**
    ```python
    global_weights = Σ(n_k/n × local_weights_k)
    ```
    where n_k = samples at client k, n = total samples
    
    ---
    
    ### Loss Function
    
    **Mean Squared Error (MSE):**
    ```python
    loss = mean((input - output)²)
    ```
    
    **Why MSE?**
    - Penalizes large errors
    - Differentiable
    - Well-understood
    - Works well for image reconstruction
    
    **Alternatives considered:**
    - L1 Loss: Too forgiving of outliers
    - Perceptual Loss: Computationally expensive
    - SSIM Loss: Non-trivial gradients
    """)


def show_best_practices():
    st.subheader("💡 Tips & Best Practices")
    
    st.markdown("""
    ## Training Tips
    
    ### 🎯 Getting Good Results
    
    1. **Start with defaults**
       - Use recommended configuration first
       - Understand baseline performance
       - Then experiment with changes
    
    2. **Gradual compression**
       - Begin with latent_dim=512 (better quality)
       - Check if results are acceptable
       - Increase compression gradually (512 → 256 → 128)
    
    3. **Sufficient training**
       - Minimum 10 rounds for meaningful results
       - 15-20 rounds for convergence
       - Monitor loss curve for plateau
    
    4. **Appropriate learning rate**
       - 0.001 is safe default
       - If loss oscillates: reduce to 0.0005
       - If training is slow: try 0.002
    
    ---
    
    ### 📈 Monitoring Training
    
    1. **Loss should decrease**
       - Steady downward trend is good
       - Plateaus are normal after initial drop
       - Increasing loss = problem
    
    2. **Check visualizations**
       - Compare original vs reconstructed
       - Look for systematic errors
       - Verify structures are preserved
    
    3. **Validate metrics**
       - PSNR should be > 18 dB
       - SSIM should be > 0.65
       - If much lower, increase latent_dim
    
    ---
    
    ### 🚀 Performance Optimization
    
    #### For Faster Training
    
    1. **Use GPU if available**
       - 5-10x speedup over CPU
       - Set device='cuda' or 'auto'
    
    2. **Increase batch size**
       - Use 4 or 8 instead of 2
       - Requires more memory
       - Better GPU utilization
    
    3. **Reduce samples**
       - Samples_per_client=10 for quick tests
       - Increase to 20-30 for final training
    
    4. **Fewer rounds for testing**
       - Quick demo: 5 rounds
       - Test configs: 10 rounds
       - Final training: 15-25 rounds
    
    #### For Better Quality
    
    1. **Increase latent dimension**
       - 512 or 1024 for higher quality
       - Trade-off: less compression
    
    2. **More training rounds**
       - 20-30 rounds for better convergence
       - Monitor loss curve for plateau
    
    3. **More local epochs**
       - 3-5 local epochs per round
       - Risk: overfitting on client data
    
    4. **More samples**
       - 30-50 samples per client
       - Better generalization
       - Longer training time
    
    ---
    
    ### 🏥 Federated Learning Best Practices
    
    1. **Data heterogeneity**
       - Real hospitals have different data distributions
       - Synthetic data is uniform (limitation)
       - Consider different noise levels per client
    
    2. **Client selection**
       - Use client_fraction < 1.0 for large scale
       - Simulates partial participation
       - More realistic FL scenario
    
    3. **Communication efficiency**
       - Fewer rounds with more local epochs
       - vs. more rounds with fewer local epochs
       - Balance: 15 rounds × 2 epochs is good
    
    4. **Convergence criteria**
       - Stop when loss change < 0.001
       - Or when validation improves
       - Don't overtrain
    
    ---
    
    ### 📊 Data Preparation
    
    1. **Synthetic data (default)**
       - Good for testing and learning
       - Realistic brain-like structures
       - No privacy concerns
    
    2. **Real medical data**
       - Place .nii/.nii.gz files in dataset/
       - Ensure proper anonymization
       - Verify image quality
    
    3. **Preprocessing**
       - Automatic normalization to [0, 1]
       - Automatic resizing to 64³
       - No manual intervention needed
    
    ---
    
    ### 🔧 Troubleshooting Performance
    
    **If quality is poor (PSNR < 18 dB):**
    - ✅ Increase latent_dim to 512
    - ✅ Train for more rounds (25-30)
    - ✅ Check if model converged (loss plateau)
    - ✅ Verify input data quality
    
    **If training is unstable (loss increases):**
    - ✅ Reduce learning_rate to 0.0005
    - ✅ Check for NaN values in output
    - ✅ Reduce batch_size to 1
    - ✅ Restart training from scratch
    
    **If too slow:**
    - ✅ Use GPU (set device='cuda')
    - ✅ Increase batch_size (if memory allows)
    - ✅ Reduce num_clients or samples_per_client
    - ✅ Use quick demo mode first
    
    ---
    
    ### 💾 Saving and Loading
    
    1. **Automatic checkpoints**
       - Model saved every 5 rounds
       - Final model saved at end
       - Training history preserved
    
    2. **Resume training**
       - Load global_model_round_X.pt
       - Continue from that point
       - Useful for interrupted training
    
    3. **Export for deployment**
       - Use global_model_final.pt
       - Contains complete trained model
       - Can be loaded with torch.load()
    
    ---
    
    ### 📈 Experiment Tracking
    
    1. **Document configurations**
       - config.json saved automatically
       - Note what worked/didn't work
       - Compare different runs
    
    2. **Track metrics**
       - Download training_history.json
       - Create comparison charts
       - Identify best configuration
    
    3. **Save visualizations**
       - Download quality_analysis.png
       - Compare across experiments
       - Share results with team
    """)


def show_faq():
    st.subheader("❓ Frequently Asked Questions")
    
    st.markdown("""
    ## General Questions
    
    **Q: Do I need real medical data to use this?**  
    A: No! The system generates synthetic brain-like volumes automatically. Real data is optional.
    
    **Q: Is this suitable for clinical diagnosis?**  
    A: No. This is a research/educational tool. Clinical use requires extensive validation and regulatory approval.
    
    **Q: Can I use this on real patient data?**  
    A: Only if properly anonymized and you have appropriate ethical approval. Be cautious with PHI.
    
    **Q: Does this work with other types of medical images?**  
    A: Yes, but requires modification. Currently optimized for brain MRI. Can adapt to CT, PET, etc.
    
    ---
    
    ## Technical Questions
    
    **Q: Why is training slow on my computer?**  
    A: 3D convolutions are computationally intensive. GPU recommended. Try reducing samples_per_client or batch_size.
    
    **Q: What's the minimum hardware required?**  
    A: 8GB RAM, modern CPU. GPU with 4GB+ VRAM recommended but not required.
    
    **Q: Can I run this on GPU?**  
    A: Yes! Set device='cuda' or 'auto'. Requires CUDA-capable GPU and PyTorch with CUDA support.
    
    **Q: How much disk space needed?**  
    A: ~500 MB for code + dependencies, ~200 MB for models during training.
    
    ---
    
    ## Federated Learning Questions
    
    **Q: Is this "real" federated learning?**  
    A: It's a local simulation. Real FL would run across multiple machines. The algorithm (FedAvg) is authentic.
    
    **Q: Why simulate multiple clients on one computer?**  
    A: For education, testing, and research without needing distributed infrastructure.
    
    **Q: Can I deploy this across real hospitals?**  
    A: Technically yes, but requires:
       - Network infrastructure
       - Security protocols (encryption, authentication)
       - Differential privacy
       - Institutional agreements
       
    **Q: What aggregation algorithms are supported?**  
    A: Currently FedAvg (Federated Averaging). Can be extended to FedProx, FedNova, etc.
    
    ---
    
    ## Compression Questions
    
    **Q: Why 1024x compression? Isn't that too much?**  
    A: It's extreme but demonstrates the capability. Use 512x or 256x for better quality.
    
    **Q: How does this compare to JPEG/PNG?**  
    A: Different use cases. JPEG: lossless/near-lossless. This: extreme compression with acceptable quality.
    
    **Q: Can I decompress and get exact original back?**  
    A: No, it's lossy compression. Some information is permanently lost in compression.
    
    **Q: What parts of the image are lost?**  
    A: Fine details, sharp edges, texture. Core structures (brain lobes, major regions) preserved.
    
    ---
    
    ## Results Questions
    
    **Q: My PSNR is only 20 dB. Is this good?**  
    A: Yes! For 1024x compression, 20 dB is acceptable. It means structure is preserved despite extreme compression.
    
    **Q: Why are edges blurry in reconstructions?**  
    A: Autoencoders tend to smooth sharp transitions. This is a known limitation of MSE loss.
    
    **Q: Can I improve quality without changing compression?**  
    A: Try more training rounds, more samples, or perceptual loss functions.
    
    **Q: What SSIM value should I aim for?**  
    A: For 1024x compression: >0.7 is good. For 512x: > 0.8. For 256x: >0.85.
    
    ---
    
    ## Usage Questions
    
    **Q: Can I modify the model architecture?**  
    A: Yes! Edit models/autoencoder_3d.py. You can add layers, change dimensions, etc.
    
    **Q: How do I use the trained model in my own code?**  
    A: 
    ```python
    from models.autoencoder_3d import get_model
    import torch
    
    model = get_model(latent_dim=256, device='cpu')
    model.load_state_dict(torch.load('saved_models/global_model_final.pt'))
    
    compressed = model.compress(your_3d_volume)
    reconstructed = model.decompress(compressed)
    ```
    
    **Q: Can I export models to ONNX/TensorFlow?**  
    A: Yes, PyTorch models can be exported to ONNX. TensorFlow requires conversion tools.
    
    **Q: How do I cite this in my research?**  
    A: See the README.md for citation information.
    
    ---
    
    ## Data Questions
    
    **Q: Where can I get real medical imaging data?**  
    A: Public datasets:
       - BraTS (brain tumors)
       - Medical Segmentation Decathlon
       - ADNI (Alzheimer's)
       - UK Biobank
    
    **Q: What format should my data be in?**  
    A: NIfTI (.nii or .nii.gz). DICOM can be converted using dcm2niix.
    
    **Q: Can I use 2D images instead of 3D?**  
    A: Yes, but requires modifying the model to use Conv2D instead of Conv3D.
    
    **Q: How are synthetic volumes generated?**  
    A: Random spherical structures with Gaussian smoothing to simulate brain regions.
    """)


def show_troubleshooting():
    st.subheader("🐛 Troubleshooting Guide")
    
    st.markdown("""
    ## Common Errors and Solutions
    
    ### ❌ Out of Memory Error
    
    **Error:**
    ```
    RuntimeError: CUDA out of memory
    ```
    or
    ```
    MemoryError
    ```
    
    **Solutions:**
    1. ✅ Reduce batch_size to 1
    2. ✅ Reduce samples_per_client to 10
    3. ✅ Use CPU instead of GPU (set device='cpu')
    4. ✅ Close other applications
    5. ✅ Reduce latent_dim to 128
    
    ---
    
    ### ❌ Import Errors
    
    **Error:**
    ```
    ModuleNotFoundError: No module named 'torch'
    ```
    
    **Solution:**
    ```bash
    pip install torch torchvision scipy matplotlib scikit-image tqdm pillow pyyaml pandas seaborn streamlit
    ```
    
    **If nibabel missing:**
    ```bash
    pip install nibabel SimpleITK monai
    ```
    
    ---
    
    ### ❌ CUDA Not Available
    
    **Error:**
    ```
    CUDA not available, using CPU
    ```
    
    **This is a warning, not an error.** Training will use CPU.
    
    **To enable CUDA:**
    1. Install CUDA toolkit (11.7 or 11.8)
    2. Install PyTorch with CUDA:
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    ```
    3. Verify: `torch.cuda.is_available()` should return `True`
    
    ---
    
    ### ❌ Training Hangs / Freezes
    
    **Symptoms:** Progress bar stuck, no updates
    
    **Solutions:**
    1. ✅ Check if process is actually running (Task Manager)
    2. ✅ 3D operations are slow on CPU - be patient
    3. ✅ Reduce num_workers to 0 in dataloader (Windows compatibility)
    4. ✅ Try smaller configuration (3 clients, 5 rounds)
    
    ---
    
    ### ❌ NaN Loss
    
    **Error:**
    ```
    Round X: Loss = nan
    ```
    
    **Causes:**
    - Learning rate too high
    - Gradient explosion
    - Numerical instability
    
    **Solutions:**
    1. ✅ Reduce learning_rate to 0.0005 or 0.0001
    2. ✅ Add gradient clipping
    3. ✅ Check input data for NaN values
    4. ✅ Restart training from scratch
    
    ---
    
    ### ❌ No Visualizations Generated
    
    **Symptoms:** Logs folder empty or missing images
    
    **Solutions:**
    1. ✅ Check if matplotlib backend is working
    2. ✅ Ensure logs/ directory exists
    3. ✅ Run training to completion (visualizations generated at end)
    4. ✅ Check file permissions
    
    ---
    
    ### ❌ Poor Quality Results
    
    **Symptoms:** PSNR < 15 dB, SSIM < 0.5
    
    **Diagnosis:**
    - Insufficient training
    - Model not converged
    - Data quality issues
    - Configuration problem
    
    **Solutions:**
    1. ✅ Train for more rounds (20-30)
    2. ✅ Increase latent_dim to 512
    3. ✅ Check training loss curve (should decrease)
    4. ✅ Verify input data is normalized
    5. ✅ Try higher learning rate (0.002)
    
    ---
    
    ### ❌ Streamlit App Won't Start
    
    **Error:**
    ```
    streamlit: command not found
    ```
    
    **Solution:**
    ```bash
    pip install streamlit
    streamlit run app.py
    ```
    
    **Error:**
    ```
    Address already in use
    ```
    
    **Solution:**
    ```bash
    streamlit run app.py --server.port 8502
    ```
    
    ---
    
    ### ❌ File Not Found Errors
    
    **Error:**
    ```
    FileNotFoundError: saved_models/global_model_final.pt
    ```
    
    **Cause:** Model hasn't been trained yet
    
    **Solution:** Go to Train page and train a model first
    
    ---
    
    ### ❌ Slow Training on CPU
    
    **Symptoms:** Training taking hours
    
    **Expected times (CPU):**
    - Quick demo (5 rounds, 3 clients): 2-3 min
    - Default (15 rounds, 5 clients): 15-20 min
    - Extended (30 rounds, 10 clients): 60-90 min
    
    **If slower than expected:**
    1. ✅ Close other applications
    2. ✅ Reduce samples_per_client
    3. ✅ Reduce batch_size to 1
    4. ✅ Use fewer clients
    
    ---
    
    ### ❌ Dashboard Pages Not Loading
    
    **Symptoms:** Navigation doesn't work
    
    **Solutions:**
    1. ✅ Ensure all page files exist in pages/ directory
    2. ✅ Check __init__.py in pages/
    3. ✅ Restart Streamlit app
    4. ✅ Clear browser cache
    5. ✅ Check browser console for errors
    
    ---
    
    ## Getting Help
    
    **Still having issues?**
    
    1. Check the error message carefully
    2. Search for the error online
    3. Check project GitHub issues
    4. Ask on relevant forums (PyTorch, Federated Learning)
    
    **Information to provide when asking for help:**
    - Full error message
    - Your configuration (from logs/config.json)
    - System specifications (RAM, GPU, OS)
    - Python version: `python --version`
    - PyTorch version: `python -c "import torch; print(torch.__version__)"`
    - Steps to reproduce the error
    
    ---
    
    ## Performance Debug Checklist
    
    **Training is slow:**
    - [ ] Check if GPU is being used: `nvidia-smi`
    - [ ] Reduce batch_size or samples_per_client
    - [ ] Profile code to find bottlenecks
    - [ ] Monitor CPU/GPU usage
    
    **Out of memory:**
    - [ ] Try batch_size=1
    - [ ] Reduce samples_per_client
    - [ ] Use smaller latent_dim
    - [ ] Close other applications
    - [ ] Restart system
    
    **Results are poor:**
    - [ ] Check if training converged (loss plateau)
    - [ ] View training loss curve
    - [ ] Verify PSNR > 18 dB and SSIM > 0.65
    - [ ] Try more rounds or higher latent_dim
    - [ ] Check input data quality
    """)


if __name__ == "__main__":
    show()
