"""
Quick Demo Script
Demonstrates the federated learning system with minimal configuration
"""

import os
import sys
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.autoencoder_3d import get_model
from preprocessing.data_loader import create_federated_dataloaders
from federated.client import create_federated_clients
from federated.aggregation import FederatedAggregator
from federated.server_simulator import FederatedServer
from evaluation.metrics import evaluate_model, print_metrics
from evaluation.visualization import compare_original_reconstructed


def main():
    """Run a quick demo of the federated learning system"""
    
    print("\n" + "="*70)
    print("FEDERATED LEARNING DEMO - Quick Start")
    print("="*70 + "\n")
    
    # Configuration
    NUM_CLIENTS = 3
    NUM_ROUNDS = 5
    LOCAL_EPOCHS = 1
    SAMPLES_PER_CLIENT = 10
    BATCH_SIZE = 2
    LATENT_DIM = 128  # Smaller for faster demo
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Create model
    print("1. Creating global model...")
    global_model = get_model(latent_dim=LATENT_DIM, device=device)
    print(f"   ✓ Model created with {LATENT_DIM} latent dimensions\n")
    
    # Create federated data
    print(f"2. Creating {NUM_CLIENTS} federated clients...")
    dataloaders = create_federated_dataloaders(
        num_clients=NUM_CLIENTS,
        samples_per_client=SAMPLES_PER_CLIENT,
        batch_size=BATCH_SIZE
    )
    print(f"   ✓ Each client has {SAMPLES_PER_CLIENT} samples\n")
    
    # Create clients
    print("3. Initializing federated clients...")
    clients = create_federated_clients(global_model, dataloaders, device)
    print(f"   ✓ {len(clients)} clients ready\n")
    
    # Create aggregator and server
    print("4. Setting up federated server...")
    aggregator = FederatedAggregator(aggregation_method='fedavg')
    server = FederatedServer(global_model, clients, aggregator, device)
    print("   ✓ Server initialized\n")
    
    # Train
    print(f"5. Training for {NUM_ROUNDS} federated rounds...\n")
    history = server.train(
        num_rounds=NUM_ROUNDS,
        local_epochs=LOCAL_EPOCHS,
        learning_rate=0.001,
        client_fraction=1.0,
        save_dir='saved_models/demo'
    )
    
    # Evaluate
    print("\n6. Evaluating final model...")
    metrics = evaluate_model(server.get_global_model(), dataloaders[0], device)
    print_metrics(metrics, "Demo Results")
    
    # Visualize a sample
    print("7. Generating visualization...")
    server.get_global_model().eval()
    with torch.no_grad():
        sample = next(iter(dataloaders[0]))
        sample = sample.to(device)
        reconstructed = server.get_global_model()(sample)
        
        # Save comparison
        compare_original_reconstructed(
            sample[0].cpu(),
            reconstructed[0].cpu(),
            num_slices=3,
            save_path='logs/demo_comparison.png'
        )
    
    print("\n" + "="*70)
    print("DEMO COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Check 'logs/demo_comparison.png' for visual results")
    print("  2. Run full training: python train_federated.py")
    print("  3. Customize parameters in train_federated.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
