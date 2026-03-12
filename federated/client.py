"""
Federated Learning Client
Handles local training for a single client
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import copy


class FederatedClient:
    """
    Federated Learning Client
    Trains model locally on client's private data
    """
    
    def __init__(self, client_id, model, dataloader, device='cpu'):
        """
        Args:
            client_id: Unique identifier for this client
            model: The neural network model to train
            dataloader: DataLoader containing client's local data
            device: Device to run training on
        """
        self.client_id = client_id
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.criterion = nn.MSELoss()
        
    def set_model_parameters(self, global_weights):
        """
        Update local model with global model parameters
        
        Args:
            global_weights: State dict from global model
        """
        self.model.load_state_dict(copy.deepcopy(global_weights))
    
    def get_model_parameters(self):
        """
        Get current model parameters
        
        Returns:
            Model state dict
        """
        return copy.deepcopy(self.model.state_dict())
    
    def train_local(self, epochs=1, learning_rate=0.001):
        """
        Train model on local data
        
        Args:
            epochs: Number of local training epochs
            learning_rate: Learning rate for optimizer
            
        Returns:
            Dictionary containing training metrics
        """
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for batch_idx, data in enumerate(self.dataloader):
                data = data.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                reconstructed = self.model(data)
                loss = self.criterion(reconstructed, data)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / len(self.dataloader)
            total_loss += avg_epoch_loss
        
        avg_loss = total_loss / epochs
        
        metrics = {
            'client_id': self.client_id,
            'avg_loss': avg_loss,
            'num_samples': len(self.dataloader.dataset),
            'num_batches': len(self.dataloader)
        }
        
        return metrics
    
    def evaluate(self):
        """
        Evaluate model on local data
        
        Returns:
            Average reconstruction loss
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data in self.dataloader:
                data = data.to(self.device)
                reconstructed = self.model(data)
                loss = self.criterion(reconstructed, data)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.dataloader)
        return avg_loss


def create_federated_clients(global_model, dataloaders, device='cpu'):
    """
    Create federated clients from dataloaders
    
    Args:
        global_model: The global model to distribute
        dataloaders: List of dataloaders, one per client
        device: Device to run on
        
    Returns:
        List of FederatedClient objects
    """
    clients = []
    
    for client_id, dataloader in enumerate(dataloaders):
        # Each client gets a copy of the global model
        client_model = copy.deepcopy(global_model)
        client = FederatedClient(
            client_id=client_id,
            model=client_model,
            dataloader=dataloader,
            device=device
        )
        clients.append(client)
    
    return clients


if __name__ == "__main__":
    print("Testing Federated Client...")
    
    # This is just a test - actual usage requires proper model and data
    from models.autoencoder_3d import get_model
    from preprocessing.data_loader import create_federated_dataloaders
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = get_model(latent_dim=256, device=device)
    
    # Create federated dataloaders
    dataloaders = create_federated_dataloaders(
        num_clients=3,
        samples_per_client=10,
        batch_size=2
    )
    
    # Create clients
    clients = create_federated_clients(model, dataloaders, device)
    
    print(f"\n✓ Created {len(clients)} federated clients")
    
    # Test training on first client
    print(f"\nTesting local training on Client 0...")
    metrics = clients[0].train_local(epochs=1, learning_rate=0.001)
    print(f"Training metrics: {metrics}")
    
    print("\n✓ Client test successful!")
