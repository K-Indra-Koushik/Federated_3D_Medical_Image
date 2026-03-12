"""
Local Training Script (Non-Federated)
Train the autoencoder on a single dataset without federated learning
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.autoencoder_3d import get_model
from preprocessing.data_loader import MedicalImageDataset
from torch.utils.data import DataLoader
from evaluation.metrics import calculate_psnr, calculate_ssim


def train_local(
    model,
    dataloader,
    num_epochs=10,
    learning_rate=0.001,
    device='cpu',
    save_dir='saved_models'
):
    """
    Train model locally (non-federated)
    
    Args:
        model: The autoencoder model
        dataloader: DataLoader with training data
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
        save_dir: Directory to save models
        
    Returns:
        Training history
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    history = {
        'loss': [],
        'psnr': [],
        'ssim': []
    }
    
    print("\n" + "="*60)
    print("LOCAL TRAINING (Non-Federated)")
    print("="*60)
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Device: {device}")
    print(f"Training Samples: {len(dataloader.dataset)}")
    print("="*60 + "\n")
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_psnr = 0.0
        epoch_ssim = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{num_epochs}")
        
        for batch in pbar:
            batch = batch.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                psnr = calculate_psnr(batch, reconstructed)
                ssim = calculate_ssim(batch, reconstructed)
            
            epoch_loss += loss.item()
            epoch_psnr += psnr
            epoch_ssim += ssim
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.6f}',
                'psnr': f'{psnr:.2f}',
                'ssim': f'{ssim:.4f}'
            })
        
        # Average metrics
        avg_loss = epoch_loss / num_batches
        avg_psnr = epoch_psnr / num_batches
        avg_ssim = epoch_ssim / num_batches
        
        history['loss'].append(avg_loss)
        history['psnr'].append(avg_psnr)
        history['ssim'].append(avg_ssim)
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Loss: {avg_loss:.6f}")
        print(f"  PSNR: {avg_psnr:.2f} dB")
        print(f"  SSIM: {avg_ssim:.4f}")
        
        # Save checkpoint
        if epoch % 5 == 0:
            checkpoint_path = os.path.join(save_dir, f'local_model_epoch_{epoch}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ Checkpoint saved: {checkpoint_path}")
    
    # Save final model
    final_path = os.path.join(save_dir, 'local_model_final.pt')
    torch.save(model.state_dict(), final_path)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Final model saved: {final_path}")
    
    return history


def plot_training_history(history, save_path='logs/local_training.png'):
    """
    Plot training history
    
    Args:
        history: Dictionary with training metrics
        save_path: Path to save plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss
    axes[0].plot(history['loss'], 'b-', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_title('Reconstruction Loss')
    axes[0].grid(True, alpha=0.3)
    
    # PSNR
    axes[1].plot(history['psnr'], 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].set_title('Peak Signal-to-Noise Ratio')
    axes[1].grid(True, alpha=0.3)
    
    # SSIM
    axes[2].plot(history['ssim'], 'r-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('SSIM')
    axes[2].set_title('Structural Similarity Index')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Training plots saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    # Configuration
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    BATCH_SIZE = 4
    LATENT_DIM = 256
    NUM_SAMPLES = 50
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset
    print("\nCreating dataset...")
    dataset = MedicalImageDataset(
        data_dir=None,  # Use synthetic data
        num_synthetic=NUM_SAMPLES,
        target_shape=(64, 64, 64)
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    
    # Create model
    print("Creating model...")
    model = get_model(in_channels=1, latent_dim=LATENT_DIM, device=device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Train
    history = train_local(
        model=model,
        dataloader=dataloader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=device
    )
    
    # Plot results
    plot_training_history(history)
    
    print("\n✓ Local training script completed successfully!")
