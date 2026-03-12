"""
Federated Learning Server Simulator
Coordinates the federated learning process locally
"""

import torch
import copy
from tqdm import tqdm
import json
import os
from datetime import datetime


class FederatedServer:
    """
    Simulates federated learning server
    Coordinates training across multiple clients locally
    """
    
    def __init__(self, global_model, clients, aggregator, device='cpu'):
        """
        Args:
            global_model: Initial global model
            clients: List of FederatedClient objects
            aggregator: FederatedAggregator for weight aggregation
            device: Device to run on
        """
        self.global_model = global_model.to(device)
        self.clients = clients
        self.aggregator = aggregator
        self.device = device
        self.round_history = []
        
    def train_round(self, round_num, local_epochs=1, learning_rate=0.001, 
                   client_fraction=1.0):
        """
        Execute one round of federated learning
        
        Args:
            round_num: Current round number
            local_epochs: Number of epochs for local training
            learning_rate: Learning rate for local training
            client_fraction: Fraction of clients to select for this round
            
        Returns:
            Dictionary containing round metrics
        """
        # Select subset of clients
        num_selected = max(1, int(len(self.clients) * client_fraction))
        selected_clients = self.clients[:num_selected]  # Simple selection
        
        print(f"\n{'='*60}")
        print(f"Round {round_num}: Training {num_selected}/{len(self.clients)} clients")
        print(f"{'='*60}")
        
        # Distribute current global model to selected clients
        global_weights = self.global_model.state_dict()
        for client in selected_clients:
            client.set_model_parameters(global_weights)
        
        # Train each client locally
        client_metrics = []
        total_samples = 0
        total_loss = 0.0
        
        for client in tqdm(selected_clients, desc="Training clients"):
            metrics = client.train_local(
                epochs=local_epochs,
                learning_rate=learning_rate
            )
            client_metrics.append(metrics)
            
            total_samples += metrics['num_samples']
            total_loss += metrics['avg_loss'] * metrics['num_samples']
            
            print(f"  Client {metrics['client_id']}: "
                  f"Loss = {metrics['avg_loss']:.6f}, "
                  f"Samples = {metrics['num_samples']}")
        
        # Aggregate client updates
        print("\nAggregating client updates...")
        aggregated_weights = self.aggregator.aggregate(selected_clients)
        
        # Update global model
        self.global_model.load_state_dict(aggregated_weights)
        
        # Calculate round metrics
        avg_loss = total_loss / total_samples
        
        round_metrics = {
            'round': round_num,
            'avg_loss': avg_loss,
            'num_clients': num_selected,
            'total_samples': total_samples,
            'client_metrics': client_metrics
        }
        
        self.round_history.append(round_metrics)
        self.aggregator.log_round(round_num, {'avg_loss': avg_loss})
        
        print(f"\nRound {round_num} complete: Average Loss = {avg_loss:.6f}")
        
        return round_metrics
    
    def train(self, num_rounds=10, local_epochs=1, learning_rate=0.001,
              client_fraction=1.0, save_dir='saved_models'):
        """
        Execute full federated learning training
        
        Args:
            num_rounds: Number of federated rounds
            local_epochs: Epochs per local training
            learning_rate: Learning rate
            client_fraction: Fraction of clients per round
            save_dir: Directory to save models
            
        Returns:
            Training history
        """
        print("\n" + "="*60)
        print("FEDERATED LEARNING TRAINING")
        print("="*60)
        print(f"Total Rounds: {num_rounds}")
        print(f"Clients per Round: {int(len(self.clients) * client_fraction)}")
        print(f"Local Epochs: {local_epochs}")
        print(f"Learning Rate: {learning_rate}")
        print(f"Device: {self.device}")
        print("="*60 + "\n")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Training loop
        for round_num in range(1, num_rounds + 1):
            round_metrics = self.train_round(
                round_num=round_num,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                client_fraction=client_fraction
            )
            
            # Save checkpoint every 5 rounds
            if round_num % 5 == 0:
                checkpoint_path = os.path.join(
                    save_dir, 
                    f'global_model_round_{round_num}.pt'
                )
                self.save_model(checkpoint_path)
                print(f"\n✓ Checkpoint saved: {checkpoint_path}")
        
        # Save final model
        final_path = os.path.join(save_dir, 'global_model_final.pt')
        self.save_model(final_path)
        
        # Save training history
        history_path = os.path.join(save_dir, 'training_history.json')
        self.save_history(history_path)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Final model saved: {final_path}")
        print(f"Training history saved: {history_path}")
        
        return self.round_history
    
    def evaluate_global_model(self):
        """
        Evaluate global model on all clients
        
        Returns:
            Dictionary with evaluation metrics
        """
        print("\nEvaluating global model on all clients...")
        
        # Distribute global model
        global_weights = self.global_model.state_dict()
        for client in self.clients:
            client.set_model_parameters(global_weights)
        
        # Evaluate on each client
        total_loss = 0.0
        total_samples = 0
        
        for client in self.clients:
            loss = client.evaluate()
            num_samples = len(client.dataloader.dataset)
            
            total_loss += loss * num_samples
            total_samples += num_samples
            
            print(f"  Client {client.client_id}: Loss = {loss:.6f}")
        
        avg_loss = total_loss / total_samples
        
        print(f"\nGlobal Average Loss: {avg_loss:.6f}")
        
        return {
            'avg_loss': avg_loss,
            'total_samples': total_samples
        }
    
    def save_model(self, path):
        """Save global model"""
        torch.save(self.global_model.state_dict(), path)
    
    def load_model(self, path):
        """Load global model"""
        self.global_model.load_state_dict(torch.load(path))
    
    def save_history(self, path):
        """Save training history to JSON"""
        # Convert to JSON-serializable format
        history_json = []
        for round_data in self.round_history:
            round_json = {
                'round': round_data['round'],
                'avg_loss': round_data['avg_loss'],
                'num_clients': round_data['num_clients'],
                'total_samples': round_data['total_samples']
            }
            history_json.append(round_json)
        
        with open(path, 'w') as f:
            json.dump(history_json, f, indent=2)
    
    def get_global_model(self):
        """Get the current global model"""
        return self.global_model


if __name__ == "__main__":
    print("Testing Federated Server...")
    
    from models.autoencoder_3d import get_model
    from preprocessing.data_loader import create_federated_dataloaders
    from federated.client import create_federated_clients
    from federated.aggregation import FederatedAggregator
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create components
    global_model = get_model(latent_dim=128, device=device)
    
    dataloaders = create_federated_dataloaders(
        num_clients=3,
        samples_per_client=10,
        batch_size=2
    )
    
    clients = create_federated_clients(global_model, dataloaders, device)
    aggregator = FederatedAggregator(aggregation_method='fedavg')
    
    # Create server
    server = FederatedServer(global_model, clients, aggregator, device)
    
    print("\nTesting single round...")
    server.train_round(round_num=1, local_epochs=1, learning_rate=0.001)
    
    print("\n✓ Server test successful!")
