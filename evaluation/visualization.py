"""
Visualization utilities for medical image compression
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import os


def visualize_3d_slices(volume, num_slices=5, title="3D Volume Slices", save_path=None):
    """
    Visualize slices from a 3D volume
    
    Args:
        volume: 3D numpy array or tensor (D, H, W) or (1, D, H, W)
        num_slices: Number of slices to display
        title: Title for the plot
        save_path: Optional path to save the figure
    """
    # Convert to numpy if tensor
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().numpy()
    
    # Remove channel dimension if present
    if volume.ndim == 4:
        volume = volume[0]
    
    depth = volume.shape[0]
    slice_indices = np.linspace(0, depth - 1, num_slices, dtype=int)
    
    fig, axes = plt.subplots(1, num_slices, figsize=(15, 3))
    
    if num_slices == 1:
        axes = [axes]
    
    for idx, slice_idx in enumerate(slice_indices):
        axes[idx].imshow(volume[slice_idx], cmap='gray')
        axes[idx].set_title(f'Slice {slice_idx}')
        axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_original_reconstructed(original, reconstructed, num_slices=5, save_path=None):
    """
    Compare original and reconstructed 3D volumes side by side
    
    Args:
        original: Original 3D volume
        reconstructed: Reconstructed 3D volume
        num_slices: Number of slices to display
        save_path: Optional path to save the figure
    """
    # Convert to numpy if tensor
    if isinstance(original, torch.Tensor):
        original = original.detach().cpu().numpy()
    if isinstance(reconstructed, torch.Tensor):
        reconstructed = reconstructed.detach().cpu().numpy()
    
    # Remove channel dimension if present
    if original.ndim == 4:
        original = original[0]
    if reconstructed.ndim == 4:
        reconstructed = reconstructed[0]
    
    depth = original.shape[0]
    slice_indices = np.linspace(0, depth - 1, num_slices, dtype=int)
    
    fig, axes = plt.subplots(2, num_slices, figsize=(15, 6))
    
    for idx, slice_idx in enumerate(slice_indices):
        # Original
        axes[0, idx].imshow(original[slice_idx], cmap='gray', vmin=0, vmax=1)
        axes[0, idx].set_title(f'Original - Slice {slice_idx}')
        axes[0, idx].axis('off')
        
        # Reconstructed
        axes[1, idx].imshow(reconstructed[slice_idx], cmap='gray', vmin=0, vmax=1)
        axes[1, idx].set_title(f'Reconstructed - Slice {slice_idx}')
        axes[1, idx].axis('off')
    
    plt.suptitle('Original vs Reconstructed Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved comparison: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_compression_quality(original, reconstructed, metrics, save_path=None):
    """
    Visualize compression quality with metrics
    
    Args:
        original: Original volume
        reconstructed: Reconstructed volume
        metrics: Dictionary with PSNR, SSIM, etc.
        save_path: Optional path to save the figure
    """
    # Convert to numpy
    if isinstance(original, torch.Tensor):
        original = original.detach().cpu().numpy()
    if isinstance(reconstructed, torch.Tensor):
        reconstructed = reconstructed.detach().cpu().numpy()
    
    # Remove channel dimension
    if original.ndim == 4:
        original = original[0]
    if reconstructed.ndim == 4:
        reconstructed = reconstructed[0]
    
    # Select middle slices
    depth = original.shape[0]
    slice_indices = [depth // 4, depth // 2, 3 * depth // 4]
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    for row, slice_idx in enumerate(slice_indices):
        # Original
        axes[row, 0].imshow(original[slice_idx], cmap='gray', vmin=0, vmax=1)
        axes[row, 0].set_title(f'Original (Slice {slice_idx})')
        axes[row, 0].axis('off')
        
        # Reconstructed
        axes[row, 1].imshow(reconstructed[slice_idx], cmap='gray', vmin=0, vmax=1)
        axes[row, 1].set_title(f'Reconstructed (Slice {slice_idx})')
        axes[row, 1].axis('off')
        
        # Difference
        diff = np.abs(original[slice_idx] - reconstructed[slice_idx])
        im = axes[row, 2].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
        axes[row, 2].set_title(f'Difference (Slice {slice_idx})')
        axes[row, 2].axis('off')
        plt.colorbar(im, ax=axes[row, 2], fraction=0.046, pad=0.04)
    
    # Add metrics text
    metrics_text = f"PSNR: {metrics.get('psnr', 0):.2f} dB\n"
    metrics_text += f"SSIM: {metrics.get('ssim', 0):.4f}\n"
    metrics_text += f"MSE: {metrics.get('mse', 0):.6f}\n"
    metrics_text += f"Compression: {metrics.get('compression_ratio', 0):.2f}x"
    
    fig.text(0.5, 0.98, metrics_text, ha='center', va='top', 
             fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Compression Quality Analysis', fontsize=14, fontweight='bold', y=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved quality analysis: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(history, save_path=None):
    """
    Plot training curves from history
    
    Args:
        history: List of dicts with 'round' and 'avg_loss' keys
        save_path: Optional path to save the figure
    """
    rounds = [h['round'] for h in history]
    losses = [h['avg_loss'] for h in history]
    
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, losses, 'b-', linewidth=2, marker='o', markersize=6)
    plt.xlabel('Federated Round', fontsize=12)
    plt.ylabel('Average Loss', fontsize=12)
    plt.title('Federated Learning Training Progress', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved training curve: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_federated_metrics(history, save_path=None):
    """
    Plot comprehensive federated learning metrics
    
    Args:
        history: Training history with multiple metrics
        save_path: Optional path to save the figure
    """
    if isinstance(history, list) and len(history) > 0:
        # Extract from list of dicts
        rounds = [h.get('round', i+1) for i, h in enumerate(history)]
        
        # Check what metrics are available
        has_loss = 'avg_loss' in history[0]
        has_psnr = 'psnr' in history[0]
        has_ssim = 'ssim' in history[0]
        
        num_plots = sum([has_loss, has_psnr, has_ssim])
        
        if num_plots == 0:
            print("No metrics found in history")
            return
        
        fig, axes = plt.subplots(1, num_plots, figsize=(6*num_plots, 4))
        if num_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        if has_loss:
            losses = [h['avg_loss'] for h in history]
            axes[plot_idx].plot(rounds, losses, 'b-', linewidth=2, marker='o')
            axes[plot_idx].set_xlabel('Round')
            axes[plot_idx].set_ylabel('MSE Loss')
            axes[plot_idx].set_title('Reconstruction Loss')
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        if has_psnr:
            psnr = [h['psnr'] for h in history]
            axes[plot_idx].plot(rounds, psnr, 'g-', linewidth=2, marker='s')
            axes[plot_idx].set_xlabel('Round')
            axes[plot_idx].set_ylabel('PSNR (dB)')
            axes[plot_idx].set_title('Peak Signal-to-Noise Ratio')
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        if has_ssim:
            ssim = [h['ssim'] for h in history]
            axes[plot_idx].plot(rounds, ssim, 'r-', linewidth=2, marker='^')
            axes[plot_idx].set_xlabel('Round')
            axes[plot_idx].set_ylabel('SSIM')
            axes[plot_idx].set_title('Structural Similarity')
            axes[plot_idx].grid(True, alpha=0.3)
        
        plt.suptitle('Federated Learning Metrics', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved metrics plot: {save_path}")
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Create dummy 3D volume
    volume = np.random.rand(64, 64, 64)
    
    print("Testing 3D slice visualization...")
    visualize_3d_slices(volume, num_slices=5, title="Test Volume")
    
    # Create dummy comparison
    print("\nTesting comparison visualization...")
    original = np.random.rand(64, 64, 64)
    noise = np.random.randn(64, 64, 64) * 0.1
    reconstructed = np.clip(original + noise, 0, 1)
    
    compare_original_reconstructed(original, reconstructed, num_slices=5)
    
    # Test quality visualization
    print("\nTesting quality visualization...")
    metrics = {
        'psnr': 28.5,
        'ssim': 0.85,
        'mse': 0.012,
        'compression_ratio': 256.0
    }
    
    visualize_compression_quality(original, reconstructed, metrics)
    
    # Test training curves
    print("\nTesting training curves...")
    history = [
        {'round': 1, 'avg_loss': 0.5},
        {'round': 2, 'avg_loss': 0.4},
        {'round': 3, 'avg_loss': 0.3},
        {'round': 4, 'avg_loss': 0.25},
        {'round': 5, 'avg_loss': 0.2}
    ]
    
    plot_training_curves(history)
    
    print("\n✓ Visualization test successful!")
