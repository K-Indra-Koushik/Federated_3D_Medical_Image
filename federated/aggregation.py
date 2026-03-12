"""
Federated Averaging (FedAvg) Algorithm
Aggregates model weights from multiple clients
"""

import torch
import copy
from collections import OrderedDict


def federated_averaging(client_weights_list, client_sizes=None):
    """
    Perform Federated Averaging (FedAvg)
    
    Average the model weights from multiple clients,
    optionally weighted by the number of samples per client.
    
    Args:
        client_weights_list: List of state_dicts from clients
        client_sizes: Optional list of dataset sizes for weighted averaging
        
    Returns:
        Aggregated global model state_dict
    """
    if len(client_weights_list) == 0:
        raise ValueError("Cannot aggregate empty list of weights")
    
    # If no client sizes provided, use uniform weighting
    if client_sizes is None:
        client_sizes = [1.0] * len(client_weights_list)
    
    # Normalize weights to sum to 1
    total_size = sum(client_sizes)
    weights = [size / total_size for size in client_sizes]
    
    # Initialize global weights with first client
    global_weights = OrderedDict()
    
    # Get all parameter names from first client
    param_names = list(client_weights_list[0].keys())
    
    # Average each parameter
    for param_name in param_names:
        # Start with zeros
        global_weights[param_name] = torch.zeros_like(
            client_weights_list[0][param_name]
        ).float()
        
        # Weighted sum of all client parameters
        for client_weight, weight in zip(client_weights_list, weights):
            global_weights[param_name] += weight * client_weight[param_name].float()
    
    return global_weights


def aggregate_client_updates(clients):
    """
    Aggregate model weights from federated clients
    
    Args:
        clients: List of FederatedClient objects
        
    Returns:
        Aggregated global model state_dict
    """
    # Collect weights and sizes from all clients
    client_weights = []
    client_sizes = []
    
    for client in clients:
        weights = client.get_model_parameters()
        size = len(client.dataloader.dataset)
        
        client_weights.append(weights)
        client_sizes.append(size)
    
    # Perform federated averaging
    global_weights = federated_averaging(client_weights, client_sizes)
    
    return global_weights


def distribute_global_model(global_weights, clients):
    """
    Distribute global model to all clients
    
    Args:
        global_weights: Global model state_dict
        clients: List of FederatedClient objects
    """
    for client in clients:
        client.set_model_parameters(global_weights)


class FederatedAggregator:
    """
    Manages the aggregation process in federated learning
    """
    
    def __init__(self, aggregation_method='fedavg'):
        """
        Args:
            aggregation_method: Method to use for aggregation ('fedavg', 'uniform')
        """
        self.aggregation_method = aggregation_method
        self.history = []
    
    def aggregate(self, clients):
        """
        Aggregate updates from clients
        
        Args:
            clients: List of FederatedClient objects
            
        Returns:
            Aggregated global model weights
        """
        if self.aggregation_method == 'fedavg':
            global_weights = aggregate_client_updates(clients)
        elif self.aggregation_method == 'uniform':
            # Uniform averaging (ignore dataset sizes)
            client_weights = [c.get_model_parameters() for c in clients]
            global_weights = federated_averaging(client_weights, client_sizes=None)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        return global_weights
    
    def log_round(self, round_num, metrics):
        """
        Log metrics from a federated round
        
        Args:
            round_num: Current round number
            metrics: Dictionary of metrics to log
        """
        self.history.append({
            'round': round_num,
            **metrics
        })
    
    def get_history(self):
        """
        Get aggregation history
        
        Returns:
            List of dictionaries containing round metrics
        """
        return self.history


if __name__ == "__main__":
    print("Testing Federated Aggregation...")
    
    # Create dummy weights to test aggregation
    import torch
    
    # Simulate 3 clients with different model weights
    dummy_weights_1 = OrderedDict({
        'layer1': torch.tensor([1.0, 2.0, 3.0]),
        'layer2': torch.tensor([4.0, 5.0])
    })
    
    dummy_weights_2 = OrderedDict({
        'layer1': torch.tensor([2.0, 3.0, 4.0]),
        'layer2': torch.tensor([5.0, 6.0])
    })
    
    dummy_weights_3 = OrderedDict({
        'layer1': torch.tensor([3.0, 4.0, 5.0]),
        'layer2': torch.tensor([6.0, 7.0])
    })
    
    client_weights = [dummy_weights_1, dummy_weights_2, dummy_weights_3]
    
    # Test uniform averaging
    print("\nTesting uniform averaging...")
    global_weights_uniform = federated_averaging(client_weights)
    print("layer1:", global_weights_uniform['layer1'])
    print("layer2:", global_weights_uniform['layer2'])
    
    # Test weighted averaging
    print("\nTesting weighted averaging...")
    client_sizes = [10, 20, 30]  # Client 3 has most data
    global_weights_weighted = federated_averaging(client_weights, client_sizes)
    print("layer1:", global_weights_weighted['layer1'])
    print("layer2:", global_weights_weighted['layer2'])
    
    # Test aggregator
    print("\nTesting FederatedAggregator...")
    aggregator = FederatedAggregator(aggregation_method='fedavg')
    aggregator.log_round(1, {'loss': 0.5, 'accuracy': 0.8})
    aggregator.log_round(2, {'loss': 0.4, 'accuracy': 0.85})
    
    history = aggregator.get_history()
    print("History:", history)
    
    print("\n✓ Aggregation test successful!")
