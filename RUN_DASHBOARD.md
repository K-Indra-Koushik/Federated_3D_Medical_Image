# 🚀 Running the Dashboard

## Quick Start

### 1. Install Dependencies

Make sure Streamlit is installed:

```bash
pip install streamlit
```

Or install all dependencies:

```bash
pip install -r requirements.txt
```

### 2. Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard will open automatically in your default browser at:
```
http://localhost:8501
```

### 3. Navigate the Dashboard

Use the sidebar to access different pages:

- **🏠 Home**: Overview and project information
- **⚙️ Configuration**: Set training parameters
- **🚀 Train Model**: Execute training and monitor progress
- **📈 Results**: View training history and visualizations
- **🔬 Evaluation**: Test model quality and compression
- **📚 Documentation**: Comprehensive user guide

---

## Dashboard Features

### 🏠 Home Page

- Project overview
- Quick statistics
- Recent activity
- Navigation help

### ⚙️ Configuration Page

**4 Configuration Tabs:**

1. **Federated Learning**: Clients, rounds, epochs
2. **Model Architecture**: Latent dimension selection
3. **Data Settings**: Samples, batch size, data source
4. **Training Parameters**: Learning rate, device

**Features:**
- Interactive sliders and dropdowns
- Real-time compression ratio calculation
- Estimated training time
- Save/load configurations to JSON
- Preset templates

**Recommended Settings:**
- Quick Test: 3 clients, 5 rounds, latent_dim=128
- Balanced: 5 clients, 15 rounds, latent_dim=256 ⭐
- High Quality: 5 clients, 25 rounds, latent_dim=512

### 🚀 Train Model Page

**Training Controls:**
- ▶️ Start Training (full run)
- 🔄 Quick Demo (5 rounds)
- ⏸️ Pause/Resume
- ⏹️ Stop

**Monitoring:**
- Real-time progress bars
- Round-by-round updates
- Loss curve plotting
- ETA display
- Final metrics summary

**What happens during training:**
1. Configuration loaded
2. Clients initialized with data
3. Server starts federated rounds
4. Models trained and aggregated
5. Results saved automatically

### 📈 Results Page

**Visualizations:**
- Training loss curve
- Improvement percentage
- Round-by-round metrics table
- Loss distribution histogram
- Quality analysis images

**Downloads:**
- Training history (JSON)
- Metrics table (CSV)
- All visualizations (PNG)
- Model checkpoints

**Statistics:**
- Best/worst rounds
- Average loss per round
- Total training time
- Convergence analysis

### 🔬 Evaluation Page

**Metrics Display:**
- MSE (Mean Squared Error)
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity)
- Compression ratio
- Quality rating (Excellent/Good/Fair/Poor)

**Visual Comparisons:**
- Original vs Reconstructed slices
- Difference maps (error visualization)
- 3D volume projections
- Quality analysis charts

**Live Testing:**
- Test on new synthetic volume
- Upload your own NIfTI file
- Real-time metrics calculation
- Side-by-side comparison

### 📚 Documentation Page

**8 Comprehensive Sections:**
1. Overview: What this project is about
2. Quick Start: Get running in 3 steps
3. Configuration Guide: Detailed parameter explanations
4. Understanding Metrics: PSNR, SSIM, compression
5. Model Architecture: Technical deep-dive
6. Best Practices: Tips for great results
7. FAQ: Common questions answered
8. Troubleshooting: Solutions to common issues

---

## Usage Workflow

### First Time Users

**Step 1: Configure**
1. Go to Configuration page
2. Use default settings (or customize)
3. Click "Save Configuration"

**Step 2: Train**
1. Go to Train Model page
2. Click "Quick Demo (5 rounds)" for fast test
3. Wait 2-3 minutes for completion

**Step 3: View Results**
1. Go to Results page
2. Check training curve (should decrease)
3. Download visualizations

**Step 4: Evaluate**
1. Go to Evaluation page
2. Check quality metrics
3. View comparison images
4. Assess compression quality

### Experienced Users

**Quick Training:**
```bash
# Terminal (faster)
python train_federated.py

# Dashboard (monitoring)
streamlit run app.py → Train → Start Training
```

**Experiment Tracking:**
1. Save configurations with descriptive names
2. Compare results across runs
3. Download metrics for analysis
4. Create comparison charts

---

## Advanced Options

### Custom Port

If port 8501 is already in use:

```bash
streamlit run app.py --server.port 8502
```

### Headless Mode (No Browser)

```bash
streamlit run app.py --server.headless true
```

Access manually at: http://localhost:8501

### Network Access

Allow access from other devices on your network:

```bash
streamlit run app.py --server.address 0.0.0.0
```

**Warning:** Only use on trusted networks!

### Configuration File

Streamlit settings can be customized in:
```
~/.streamlit/config.toml
```

Example:
```toml
[theme]
primaryColor = "#F63366"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"

[server]
port = 8501
enableCORS = false
```

---

## Keyboard Shortcuts

While dashboard is focused:

- `R` - Rerun app (refresh)
- `Ctrl+C` - Stop Streamlit server (in terminal)
- `Ctrl+R` - Refresh browser page
- `Ctrl+Shift+R` - Hard refresh (clear cache)

---

## Troubleshooting

### Dashboard Won't Start

**Error: `streamlit: command not found`**
```bash
pip install streamlit
```

**Error: `Address already in use`**
```bash
# Find and kill process on port 8501 (Windows)
netstat -ano | findstr :8501
taskkill /PID <PID> /F

# Then restart
streamlit run app.py
```

**Error: `ModuleNotFoundError`**
```bash
pip install -r requirements.txt
```

### Pages Not Loading

1. Clear browser cache
2. Restart Streamlit server
3. Check error in terminal
4. Verify all files in pages/ exist

### Training Stuck

1. Check terminal for errors
2. Monitor Task Manager (CPU/RAM usage)
3. Be patient - 3D training is slow on CPU
4. Try smaller configuration

### Blank Visualizations

1. Ensure training completed successfully
2. Check logs/ directory for images
3. Verify matplotlib is installed
4. Refresh the page

---

## Performance Tips

### For Smooth Dashboard Experience

1. **Use modern browser**: Chrome, Firefox, Edge
2. **Close unused tabs**: Reduce memory usage
3. **Fullscreen mode**: Better visibility
4. **Zoom**: Ctrl+Plus/Minus for scaling

### For Fast Training

1. **Use GPU**: 5-10x faster than CPU
2. **Reduce samples**: Quick iterations
3. **Use Quick Demo**: 5 rounds instead of 15
4. **Batch operations**: Train multiple configs via CLI

---

## Data Files and Outputs

### Configuration Files
- `logs/config.json` - Saved parameters
- Custom configs in Configuration page

### Training Outputs
- `saved_models/global_model_final.pt` - Final model
- `saved_models/global_model_round_X.pt` - Checkpoints
- `logs/training_history.json` - Metrics per round

### Visualizations
- `logs/training_curve.png` - Loss over time
- `logs/comparison.png` - Original vs Reconstructed
- `logs/quality_analysis.png` - Error heatmaps
- `logs/federated_learning_results.png` - Summary

---

## Next Steps

After successfully using the dashboard:

1. **Experiment**: Try different configurations
2. **Real Data**: Add .nii files to dataset/
3. **Fine-tune**: Optimize for your use case
4. **Export**: Use trained models in production
5. **Research**: Explore federated learning algorithms

---

## Command Line Alternative

Prefer terminal? You can still use:

```bash
# Quick demo
python demo.py

# Full training
python train_federated.py

# View results
ls logs/
```

Dashboard and CLI can be used interchangeably!

---

## Getting Help

**In Dashboard:**
- Go to Documentation page
- Check FAQ and Troubleshooting sections

**Online:**
- Check GitHub repository
- Search error messages
- Ask on forums (PyTorch, FL community)

---

## Enjoy! 🎉

You now have a fully functional web dashboard for federated learning medical image compression.

**Happy experimenting!**
