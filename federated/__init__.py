"""Federated Learning package"""

from .client import FederatedClient, create_federated_clients
from .aggregation import (
    federated_averaging,
    aggregate_client_updates,
    distribute_global_model,
    FederatedAggregator
)
from .server_simulator import FederatedServer

__all__ = [
    'FederatedClient',
    'create_federated_clients',
    'federated_averaging',
    'aggregate_client_updates',
    'distribute_global_model',
    'FederatedAggregator',
    'FederatedServer'
]
