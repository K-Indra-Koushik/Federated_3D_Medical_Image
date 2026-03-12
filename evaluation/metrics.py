"""
Evaluation Metrics for Medical Image Compression
Includes MSE, PSNR, SSIM, and Compression Ratio
"""

import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def calculate_mse(original, reconstructed):
    """
    Calculate Mean Squared Error
    
    Args:
        original: Original image tensor
        reconstructed: Reconstructed image tensor
        
    Returns:
        MSE value
    """
    mse = torch.mean((original - reconstructed) ** 2)
    return mse.item()


def calculate_psnr(original, reconstructed, data_range=1.0):
    """
    Calculate Peak Signal-to-Noise Ratio
    
    Args:
        original: Original image tensor (batch)
        reconstructed: Reconstructed image tensor (batch)
        data_range: Range of the data (default 1.0 for normalized images)
        
    Returns:
        Average PSNR across batch
    """
    original_np = original.detach().cpu().numpy()
    reconstructed_np = reconstructed.detach().cpu().numpy()
    
    batch_size = original_np.shape[0]
    psnr_values = []
    
    for i in range(batch_size):
        # Extract single volume (remove channel dimension if present)
        if original_np.ndim == 5:  # (B, C, D, H, W)
            orig = original_np[i, 0]
            recon = reconstructed_np[i, 0]
        else:  # (B, D, H, W)
            orig = original_np[i]
            recon = reconstructed_np[i]
        
        # Calculate PSNR
        psnr_val = psnr(orig, recon, data_range=data_range)
        psnr_values.append(psnr_val)
    
    return np.mean(psnr_values)


def calculate_ssim(original, reconstructed, data_range=1.0):
    """
    Calculate Structural Similarity Index
    
    Args:
        original: Original image tensor (batch)
        reconstructed: Reconstructed image tensor (batch)
        data_range: Range of the data
        
    Returns:
        Average SSIM across batch
    """
    original_np = original.detach().cpu().numpy()
    reconstructed_np = reconstructed.detach().cpu().numpy()
    
    batch_size = original_np.shape[0]
    ssim_values = []
    
    for i in range(batch_size):
        # Extract single volume
        if original_np.ndim == 5:  # (B, C, D, H, W)
            orig = original_np[i, 0]
            recon = reconstructed_np[i, 0]
        else:  # (B, D, H, W)
            orig = original_np[i]
            recon = reconstructed_np[i]
        
        # Calculate SSIM for 3D volume
        ssim_val = ssim(orig, recon, data_range=data_range)
        ssim_values.append(ssim_val)
    
    return np.mean(ssim_values)


def calculate_compression_ratio(original_shape, latent_dim):
    """
    Calculate compression ratio
    
    Args:
        original_shape: Shape of original image (e.g., (1, 64, 64, 64))
        latent_dim: Dimension of compressed representation
        
    Returns:
        Compression ratio
    """
    original_size = np.prod(original_shape)
    compressed_size = latent_dim
    compression_ratio = original_size / compressed_size
    return compression_ratio


def evaluate_model(model, dataloader, device='cpu'):
    """
    Comprehensive evaluation of compression model
    
    Args:
        model: Trained autoencoder model
        dataloader: DataLoader with test data
        device: Device to run on
        
    Returns:
        Dictionary with all metrics
    """
    model.eval()
    
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            
            # Forward pass
            reconstructed = model(batch)
            
            # Calculate metrics
            mse = calculate_mse(batch, reconstructed)
            psnr_val = calculate_psnr(batch, reconstructed)
            ssim_val = calculate_ssim(batch, reconstructed)
            
            total_mse += mse
            total_psnr += psnr_val
            total_ssim += ssim_val
            num_batches += 1
    
    # Average metrics
    avg_mse = total_mse / num_batches
    avg_psnr = total_psnr / num_batches
    avg_ssim = total_ssim / num_batches
    
    # Compression ratio
    input_shape = (1, 64, 64, 64)
    latent_dim = model.encoder.fc.out_features
    compression_ratio = calculate_compression_ratio(input_shape, latent_dim)
    
    metrics = {
        'mse': avg_mse,
        'psnr': avg_psnr,
        'ssim': avg_ssim,
        'compression_ratio': compression_ratio
    }
    
    return metrics


def print_metrics(metrics, title="Evaluation Metrics"):
    """
    Pretty print evaluation metrics
    
    Args:
        metrics: Dictionary of metrics
        title: Title to display
    """
    print("\n" + "="*60)
    print(title)
    print("="*60)
    print(f"Mean Squared Error (MSE):      {metrics['mse']:.6f}")
    print(f"Peak Signal-to-Noise Ratio:    {metrics['psnr']:.2f} dB")
    print(f"Structural Similarity Index:   {metrics['ssim']:.4f}")
    print(f"Compression Ratio:             {metrics['compression_ratio']:.2f}x")
    print("="*60 + "\n")


def compare_metrics(metrics1, metrics2, label1="Model 1", label2="Model 2"):
    """
    Compare metrics from two models
    
    Args:
        metrics1: Metrics from first model
        metrics2: Metrics from second model
        label1: Label for first model
        label2: Label for second model
    """
    print("\n" + "="*60)
    print("METRICS COMPARISON")
    print("="*60)
    
    metrics_names = ['mse', 'psnr', 'ssim', 'compression_ratio']
    
    print(f"{'Metric':<30} {label1:<15} {label2:<15}")
    print("-"*60)
    
    for metric in metrics_names:
        val1 = metrics1.get(metric, 0)
        val2 = metrics2.get(metric, 0)
        
        if metric == 'mse':
            print(f"{'MSE':<30} {val1:<15.6f} {val2:<15.6f}")
        elif metric == 'psnr':
            print(f"{'PSNR (dB)':<30} {val1:<15.2f} {val2:<15.2f}")
        elif metric == 'ssim':
            print(f"{'SSIM':<30} {val1:<15.4f} {val2:<15.4f}")
        elif metric == 'compression_ratio':
            print(f"{'Compression Ratio':<30} {val1:<15.2f}x {val2:<15.2f}x")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    print("Testing evaluation metrics...")
    
    # Create dummy tensors
    batch_size = 2
    original = torch.rand(batch_size, 1, 64, 64, 64)
    
    # Create noisy reconstruction
    noise = torch.randn_like(original) * 0.1
    reconstructed = original + noise
    reconstructed = torch.clamp(reconstructed, 0, 1)
    
    print(f"Original shape: {original.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    
    # Test MSE
    mse = calculate_mse(original, reconstructed)
    print(f"\nMSE: {mse:.6f}")
    
    # Test PSNR
    psnr_val = calculate_psnr(original, reconstructed)
    print(f"PSNR: {psnr_val:.2f} dB")
    
    # Test SSIM
    ssim_val = calculate_ssim(original, reconstructed)
    print(f"SSIM: {ssim_val:.4f}")
    
    # Test compression ratio
    ratio = calculate_compression_ratio((1, 64, 64, 64), 256)
    print(f"Compression Ratio: {ratio:.2f}x")
    
    # Test metrics dictionary
    metrics = {
        'mse': mse,
        'psnr': psnr_val,
        'ssim': ssim_val,
        'compression_ratio': ratio
    }
    
    print_metrics(metrics, "Test Metrics")
    
    print("✓ Metrics test successful!")
