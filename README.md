

# Federated Learning-Based 3D Medical Image Compression (Local Simulation)

A complete AI research project that simulates federated learning for 3D medical image compression entirely on a local machine. The system trains a deep learning autoencoder across multiple simulated hospitals without sharing raw patient data.

## 🎯 Project Overview

This project demonstrates **privacy-preserving collaborative learning** for medical image compression using:

- **3D Convolutional Autoencoder**: Deep learning model for compressing MRI/CT scans
- **Federated Learning**: Training across multiple clients without sharing raw data
- **Local Simulation**: Complete federated system running on a single machine
- **Medical Imaging**: Support for 3D medical images (real NIfTI files or synthetic data)

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────┐
│          Federated Server (Simulator)           │
│  - Coordinates training rounds                  │
│  - Aggregates model updates (FedAvg)           │
│  - Maintains global model                       │
└──────────────┬──────────────────────────────────┘
               │
        ┌──────┴──────┐
        │             │
┌───────▼──────┐ ... ┌▼──────────────┐
│  Client 1    │     │  Client N     │
│  (Hospital)  │     │  (Hospital)   │
│              │     │               │
│ - Local Data │     │ - Local Data  │
│ - Local Model│     │ - Local Model │
│ - Training   │     │ - Training    │
└──────────────┘     └───────────────┘
```

## 📁 Project Structure

```
Federated Learning Medical/
├── dataset/                    # Medical image data (optional)
├── preprocessing/              # Data loading and preprocessing
│   ├── __init__.py
│   └── data_loader.py          # 3D medical image loaders
├── models/                     # Neural network models
│   ├── __init__.py
│   └── autoencoder_3d.py       # 3D Convolutional Autoencoder
├── federated/                  # Federated learning components
│   ├── __init__.py
│   ├── client.py               # Federated client implementation
│   ├── server_simulator.py     # Federated server simulator
│   └── aggregation.py          # FedAvg aggregation
├── training/                   # Training scripts
│   ├── __init__.py
│   ├── train_local.py          # Non-federated training
│   └── train_federated.py      # Main federated training
├── evaluation/                 # Metrics and visualization
│   ├── __init__.py
│   ├── metrics.py              # PSNR, SSIM, MSE, etc.
│   └── visualization.py        # Plotting utilities
├── saved_models/               # Trained model checkpoints
├── logs/                       # Training logs and visualizations
├── requirements.txt            # Python dependencies
├── train_federated.py          # Main execution script
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Option A: Web Dashboard (Recommended)

**Launch the interactive dashboard:**

```bash
# Easy launcher
python launch_dashboard.py

# Or directly with Streamlit
streamlit run app.py
```

The dashboard provides:
- 🎛️ Interactive configuration
- 📊 Real-time training monitoring
- 📈 Visualization gallery
- 🔬 Quality evaluation
- 📚 Comprehensive documentation

**Dashboard URL:** http://localhost:8501

See [RUN_DASHBOARD.md](RUN_DASHBOARD.md) for detailed dashboard usage.

### 2. Option B: Command Line

**Quick demo (5 rounds, 3 clients):**

```bash
python demo.py
```

**Full training with default settings:**

```bash
python train_federated.py
```

**Custom configuration:**

```bash
python train_federated.py --num_clients 5 --num_rounds 20 --local_epochs 3
```

### 3. Training Options

```bash
python train_federated.py --help
```

**Key Parameters:**
- `--num_clients`: Number of federated clients (default: 5)
- `--num_rounds`: Number of federated rounds (default: 15)
- `--local_epochs`: Local training epochs per round (default: 2)
- `--samples_per_client`: Samples per client (default: 20)
- `--batch_size`: Batch size (default: 2)
- `--latent_dim`: Compression latent dimension (default: 256)
- `--learning_rate`: Learning rate (default: 0.001)
- `--data_dir`: Directory with real NIfTI files (optional)

## 📊 Features

### 1. **3D Medical Image Compression**

- **Encoder**: Compresses 3D volumes (64×64×64) to latent vectors
- **Decoder**: Reconstructs original images from compressed representation
- **Compression Ratio**: ~1024x compression (configurable via latent_dim)

### 2. **Federated Learning Simulation**

- **Multiple Clients**: Simulates hospitals with private data partitions
- **FedAvg Algorithm**: Weighted averaging of model parameters
- **Privacy-Preserving**: Only model weights are shared, not raw data
- **Local Training**: Each client trains on its own data

### 3. **Evaluation Metrics**

- **MSE (Mean Squared Error)**: Reconstruction accuracy
- **PSNR (Peak Signal-to-Noise Ratio)**: Image quality in dB
- **SSIM (Structural Similarity Index)**: Perceptual similarity
- **Compression Ratio**: Size reduction factor

### 4. **Visualization**

- Training loss curves
- Original vs reconstructed image comparison
- Slice-by-slice visualization
- Compression quality analysis
- Difference heatmaps

## 💾 Data

### Synthetic Data (Default)

The system automatically generates realistic synthetic 3D brain-like volumes:
- No external data required
- Instant setup for testing
- Configurable number of samples

### Real Medical Images (Optional)

To use real medical images:

1. Download a public dataset (e.g., BraTS, Medical Decathlon)
2. Place NIfTI files (.nii or .nii.gz) in `dataset/` folder
3. Run with `--data_dir dataset`

**Supported formats:**
- NIfTI (.nii, .nii.gz)
- Automatically preprocessed to 64×64×64

## 🔬 Technical Details

### Model Architecture

**Encoder:**
```
Input (1, 64, 64, 64)
  ↓ Conv3D(32) + BN + ReLU → (32, 32, 32, 32)
  ↓ Conv3D(64) + BN + ReLU → (64, 16, 16, 16)
  ↓ Conv3D(128) + BN + ReLU → (128, 8, 8, 8)
  ↓ Conv3D(256) + BN + ReLU → (256, 4, 4, 4)
  ↓ Flatten → Linear(256)
Latent Vector (256)
```

**Decoder:**
```
Latent Vector (256)
  ↓ Linear(256×4×4×4) → Reshape
  ↓ ConvTranspose3D(128) + BN + ReLU
  ↓ ConvTranspose3D(64) + BN + ReLU
  ↓ ConvTranspose3D(32) + BN + ReLU
  ↓ ConvTranspose3D(1) + Sigmoid
Output (1, 64, 64, 64)
```

### Federated Averaging (FedAvg)

```python
# Weighted average of client models
global_weights = Σ(n_k/n × client_k_weights)
```

where:
- `n_k` = number of samples at client k
- `n` = total samples across all clients

### Training Flow

```
1. Initialize global model
2. For each federated round:
   a. Distribute global model to clients
   b. Each client trains locally
   c. Clients send model weights to server
   d. Server aggregates weights (FedAvg)
   e. Update global model
3. Evaluate final model
4. Generate visualizations
```

## 📈 Example Output

```
======================================================================
FEDERATED LEARNING: 3D MEDICAL IMAGE COMPRESSION
======================================================================
Device: cuda
Number of clients: 5
Federated rounds: 15
Local epochs per round: 2
Samples per client: 20
Compression ratio: 1024.00x
======================================================================

Creating federated datasets for 5 clients...
  Client 1: 20 samples
  Client 2: 20 samples
  Client 3: 20 samples
  Client 4: 20 samples
  Client 5: 20 samples

============================================================
Round 1: Training 5/5 clients
============================================================
Training clients: 100%|████████████| 5/5
  Client 0: Loss = 0.145623, Samples = 20
  Client 1: Loss = 0.142891, Samples = 20
  ...

Aggregating client updates...
Round 1 complete: Average Loss = 0.144123

[... training continues ...]

======================================================================
FINAL EVALUATION
======================================================================
Mean Squared Error (MSE):      0.012345
Peak Signal-to-Noise Ratio:    28.50 dB
Structural Similarity Index:   0.8523
Compression Ratio:             1024.00x
======================================================================
```

## 📸 Generated Visualizations

After training, the following visualizations are saved to `logs/`:

1. **training_curve.png**: Loss progression across federated rounds
2. **comparison.png**: Original vs reconstructed slices
3. **quality_analysis.png**: Detailed quality metrics with difference maps

## 🔧 Advanced Usage

### Custom Dataset

```python
from preprocessing.data_loader import MedicalImageDataset
from torch.utils.data import DataLoader

# Load custom NIfTI files
dataset = MedicalImageDataset(
    data_dir='path/to/nifti/files',
    target_shape=(64, 64, 64)
)

dataloader = DataLoader(dataset, batch_size=4)
```

### Test Single Model Component

```bash
# Test autoencoder
python models/autoencoder_3d.py

# Test data loader
python preprocessing/data_loader.py

# Test federated client
python federated/client.py

# Test metrics
python evaluation/metrics.py
```

### Non-Federated Training

For comparison, train without federated learning:

```bash
python training/train_local.py
```

## 📊 Performance Benchmarks

**Typical Results (15 rounds, 5 clients):**
- **Final PSNR**: 25-30 dB
- **Final SSIM**: 0.80-0.90
- **Compression**: 1024x (default)
- **Training Time**: 10-20 min (CPU), 2-5 min (GPU)

## 🛠️ Troubleshooting

### Out of Memory

```bash
# Reduce batch size
python train_federated.py --batch_size 1

# Reduce samples per client
python train_federated.py --samples_per_client 10

# Use smaller latent dimension
python train_federated.py --latent_dim 128
```

### Slow Training

```bash
# Use GPU if available
python train_federated.py --device cuda

# Reduce number of clients or rounds
python train_federated.py --num_clients 3 --num_rounds 10
```

## 📚 Dependencies

- **PyTorch**: Deep learning framework
- **MONAI**: Medical imaging AI toolkit
- **NiBabel**: NIfTI file reading
- **SimpleITK**: Medical image processing
- **NumPy/SciPy**: Numerical computing
- **Matplotlib**: Visualization
- **scikit-image**: Image metrics (PSNR, SSIM)

## 🎓 Research Applications

This project can be used for:

1. **Privacy-Preserving Medical AI**: Train models across hospitals without sharing patient data
2. **Medical Image Compression**: Reduce storage costs for large 3D scans
3. **Federated Learning Research**: Study aggregation algorithms and client selection
4. **Edge Computing**: Simulate deployment of AI at hospital edge devices

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@software{federated_medical_compression,
  title = {Federated Learning-Based 3D Medical Image Compression},
  author = {Your Name},
  year = {2026},
  description = {Local simulation of federated learning for medical image compression}
}
```

## 🔒 Privacy & Security

- **No Data Sharing**: Only model weights are transmitted
- **Local Training**: All data remains on client devices
- **Differential Privacy**: Can be extended with DP-SGD
- **Secure Aggregation**: Can be implemented for production

## 🚧 Future Enhancements

- [ ] Differential privacy integration
- [ ] Support for more image formats (DICOM)
- [ ] Client selection strategies
- [ ] Asynchronous federated learning
- [ ] Model compression techniques
- [ ] Multi-GPU distributed training

## 📄 License

MIT License - Feel free to use for research and education

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests.

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Built with ❤️ for privacy-preserving medical AI research**
