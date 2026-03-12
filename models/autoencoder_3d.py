"""
3D Convolutional Autoencoder for Medical Image Compression
"""

import torch
import torch.nn as nn


class Encoder3D(nn.Module):
    """
    3D Encoder for compressing medical images
    """
    def __init__(self, in_channels=1, latent_dim=256):
        super(Encoder3D, self).__init__()
        
        self.encoder = nn.Sequential(
            # Input: (B, 1, 64, 64, 64)
            nn.Conv3d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            # (B, 32, 32, 32, 32)
            
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            # (B, 64, 16, 16, 16)
            
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            # (B, 128, 8, 8, 8)
            
            nn.Conv3d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            # (B, 256, 4, 4, 4)
        )
        
        # Latent representation
        self.fc = nn.Linear(256 * 4 * 4 * 4, latent_dim)
        
    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)  # Flatten
        latent = self.fc(x)
        return latent


class Decoder3D(nn.Module):
    """
    3D Decoder for reconstructing medical images
    """
    def __init__(self, latent_dim=256, out_channels=1):
        super(Decoder3D, self).__init__()
        
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4 * 4)
        
        self.decoder = nn.Sequential(
            # Input: (B, 256, 4, 4, 4)
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            # (B, 128, 8, 8, 8)
            
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            # (B, 64, 16, 16, 16)
            
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            # (B, 32, 32, 32, 32)
            
            nn.ConvTranspose3d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Output in [0, 1]
            # (B, 1, 64, 64, 64)
        )
        
    def forward(self, latent):
        x = self.fc(latent)
        x = x.view(-1, 256, 4, 4, 4)  # Reshape
        x = self.decoder(x)
        return x


class Autoencoder3D(nn.Module):
    """
    Complete 3D Autoencoder for Medical Image Compression
    """
    def __init__(self, in_channels=1, latent_dim=256):
        super(Autoencoder3D, self).__init__()
        
        self.encoder = Encoder3D(in_channels=in_channels, latent_dim=latent_dim)
        self.decoder = Decoder3D(latent_dim=latent_dim, out_channels=in_channels)
        
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed
    
    def compress(self, x):
        """Compress image to latent representation"""
        with torch.no_grad():
            latent = self.encoder(x)
        return latent
    
    def decompress(self, latent):
        """Reconstruct image from latent representation"""
        with torch.no_grad():
            reconstructed = self.decoder(latent)
        return reconstructed
    
    def get_compression_ratio(self, input_shape=(1, 64, 64, 64), latent_dim=256):
        """Calculate compression ratio"""
        original_size = torch.prod(torch.tensor(input_shape)).item()
        compressed_size = latent_dim
        compression_ratio = original_size / compressed_size
        return compression_ratio


def get_model(in_channels=1, latent_dim=256, device='cpu'):
    """
    Factory function to create and initialize the model
    
    Args:
        in_channels: Number of input channels (1 for grayscale medical images)
        latent_dim: Dimension of latent representation
        device: Device to move model to
        
    Returns:
        Initialized Autoencoder3D model
    """
    model = Autoencoder3D(in_channels=in_channels, latent_dim=latent_dim)
    model = model.to(device)
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing 3D Autoencoder...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = get_model(in_channels=1, latent_dim=256, device=device)
    
    # Create dummy input
    batch_size = 2
    dummy_input = torch.randn(batch_size, 1, 64, 64, 64).to(device)
    
    print(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    
    # Test compression
    latent = model.compress(dummy_input)
    print(f"Latent shape: {latent.shape}")
    
    # Test decompression
    reconstructed = model.decompress(latent)
    print(f"Reconstructed shape: {reconstructed.shape}")
    
    # Compression ratio
    ratio = model.get_compression_ratio()
    print(f"Compression ratio: {ratio:.2f}x")
    
    print("\n✓ Model test successful!")
