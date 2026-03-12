"""
Federated Learning Training Script for 3D Medical Image Compression
Main script to run local federated learning simulation
"""

import os
import sys
import torch
import argparse
import json
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.autoencoder_3d import get_model
from preprocessing.data_loader import create_federated_dataloaders
from federated.client import create_federated_clients
from federated.aggregation import FederatedAggregator
from federated.server_simulator import FederatedServer
from evaluation.metrics import evaluate_model, print_metrics, calculate_psnr, calculate_ssim
from evaluation.visualization import (
    plot_training_curves,
    compare_original_reconstructed,
    visualize_compression_quality
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Federated Learning for 3D Medical Image Compression'
    )
    
    # Federated learning parameters
    parser.add_argument('--num_clients', type=int, default=5,
                      help='Number of federated clients')
    parser.add_argument('--num_rounds', type=int, default=15,
                      help='Number of federated rounds')
    parser.add_argument('--local_epochs', type=int, default=2,
                      help='Number of local training epochs per round')
    parser.add_argument('--client_fraction', type=float, default=1.0,
                      help='Fraction of clients to use per round')
    
    # Model parameters
    parser.add_argument('--latent_dim', type=int, default=256,
                      help='Latent dimension for compression')
    
    # Data parameters
    parser.add_argument('--samples_per_client', type=int, default=20,
                      help='Number of samples per client')
    parser.add_argument('--batch_size', type=int, default=2,
                      help='Batch size for training')
    parser.add_argument('--data_dir', type=str, default=None,
                      help='Directory with real medical images (optional)')
    
    # Training parameters
    parser.add_argument('--learning_rate', type=float, default=0.001,
                      help='Learning rate')
    
    # Directories
    parser.add_argument('--save_dir', type=str, default='saved_models',
                      help='Directory to save models')
    parser.add_argument('--log_dir', type=str, default='logs',
                      help='Directory to save logs and visualizations')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                      help='Device to use (cuda/cpu/auto)')
    
    return parser.parse_args()


def main():
    """Main federated learning training loop"""
    
    # Parse arguments
    args = parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print("\n" + "="*70)
    print("FEDERATED LEARNING: 3D MEDICAL IMAGE COMPRESSION")
    print("="*70)
    print(f"Device: {device}")
    print(f"Number of clients: {args.num_clients}")
    print(f"Federated rounds: {args.num_rounds}")
    print(f"Local epochs per round: {args.local_epochs}")
    print(f"Samples per client: {args.samples_per_client}")
    print(f"Batch size: {args.batch_size}")
    print(f"Latent dimension: {args.latent_dim}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*70 + "\n")
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(args.log_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"✓ Configuration saved: {config_path}\n")
    
    # Create global model
    print("Creating global model...")
    global_model = get_model(
        in_channels=1,
        latent_dim=args.latent_dim,
        device=device
    )
    
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    compression_ratio = global_model.get_compression_ratio(
        input_shape=(1, 64, 64, 64),
        latent_dim=args.latent_dim
    )
    print(f"  Compression ratio: {compression_ratio:.2f}x\n")
    
    # Create federated dataloaders
    print("Creating federated datasets...")
    dataloaders = create_federated_dataloaders(
        num_clients=args.num_clients,
        samples_per_client=args.samples_per_client,
        target_shape=(64, 64, 64),
        batch_size=args.batch_size,
        data_dir=args.data_dir
    )
    
    # Create federated clients
    print("\nCreating federated clients...")
    clients = create_federated_clients(global_model, dataloaders, device)
    print(f"✓ Created {len(clients)} clients\n")
    
    # Create aggregator
    aggregator = FederatedAggregator(aggregation_method='fedavg')
    
    # Create federated server
    print("Initializing federated server...")
    server = FederatedServer(
        global_model=global_model,
        clients=clients,
        aggregator=aggregator,
        device=device
    )
    print("✓ Federated server ready\n")
    
    # Train
    print("Starting federated training...\n")
    history = server.train(
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        client_fraction=args.client_fraction,
        save_dir=args.save_dir
    )
    
    # Evaluate final model
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    final_metrics = server.evaluate_global_model()
    
    # Evaluate on first client's data for detailed metrics
    test_client = clients[0]
    detailed_metrics = evaluate_model(
        server.get_global_model(),
        test_client.dataloader,
        device
    )
    
    print_metrics(detailed_metrics, "Final Model Performance")
    
    # Visualize results
    print("Generating visualizations...")
    
    # Plot training curve
    curve_path = os.path.join(args.log_dir, 'training_curve.png')
    plot_training_curves(history, save_path=curve_path)
    
    # Visualize compression quality on a sample
    server.get_global_model().eval()
    with torch.no_grad():
        # Get a sample from first client
        sample = next(iter(test_client.dataloader))
        sample = sample.to(device)
        
        # Get reconstruction
        reconstructed = server.get_global_model()(sample)
        
        # Take first item in batch
        original_vol = sample[0].cpu()
        recon_vol = reconstructed[0].cpu()
        
        # Calculate metrics for this sample
        sample_psnr = calculate_psnr(sample[0:1], reconstructed[0:1])
        sample_ssim = calculate_ssim(sample[0:1], reconstructed[0:1])
        
        sample_metrics = {
            'psnr': sample_psnr,
            'ssim': sample_ssim,
            'mse': detailed_metrics['mse'],
            'compression_ratio': detailed_metrics['compression_ratio']
        }
        
        # Compare visualization
        compare_path = os.path.join(args.log_dir, 'comparison.png')
        compare_original_reconstructed(
            original_vol,
            recon_vol,
            num_slices=5,
            save_path=compare_path
        )
        
        # Quality visualization
        quality_path = os.path.join(args.log_dir, 'quality_analysis.png')
        visualize_compression_quality(
            original_vol,
            recon_vol,
            sample_metrics,
            save_path=quality_path
        )
    
    # Save final summary
    summary = {
        'configuration': vars(args),
        'metrics': detailed_metrics,
        'training_rounds': len(history),
        'final_loss': history[-1]['avg_loss'] if history else None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    summary_path = os.path.join(args.log_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\n✓ Summary saved: {summary_path}")
    
    print("\n" + "="*70)
    print("FEDERATED LEARNING COMPLETE!")
    print("="*70)
    print(f"Final model: {os.path.join(args.save_dir, 'global_model_final.pt')}")
    print(f"Visualizations: {args.log_dir}/")
    print(f"Compression ratio: {detailed_metrics['compression_ratio']:.2f}x")
    print(f"Final PSNR: {detailed_metrics['psnr']:.2f} dB")
    print(f"Final SSIM: {detailed_metrics['ssim']:.4f}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
