import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer
    Enables the model to understand sequence order
    """
    def __init__(self, d_model, max_len=5000):
        """
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Input tensor [batch, seq_len, d_model]
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return x


class VelocityTransformer(nn.Module):
    """
    Transformer-based IMU velocity estimation network
    
    Architecture:
        - Input projection: [6 -> d_model]
        - Positional encoding
        - Multi-layer Transformer encoder
        - Global average pooling
        - Output head: [d_model -> 2]
    
    Input:  [batch, 6, window_size]
    Output: [batch, 2] (forward_vel, lateral_vel)
    """
    def __init__(self, input_dim=6, d_model=128, nhead=4, 
                 num_layers=3, dim_feedforward=256, dropout=0.1, 
                 max_seq_len=500):
        """
        Args:
            input_dim: Number of input channels (3 acc + 3 gyr = 6)
            d_model: Hidden dimension of Transformer
            nhead: Number of attention heads
            num_layers: Number of Transformer encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            max_seq_len: Maximum sequence length (should be >= window_size)
        """
        super(VelocityTransformer, self).__init__()
        
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.output_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor [batch, 6, window_size]
            
        Returns:
            Predicted velocities [batch, 2]
        """
        
        x = x.permute(0, 2, 1)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.output_head(x)
        
        return x