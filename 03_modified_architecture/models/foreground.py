"""Framewise optical-flow U-Net with the OCLR clip interface."""
from torch import nn

from .unet import UNet_encoder, UNet_decoder


class ForegroundCNN(nn.Module):
    def __init__(self, in_channels=4, features=16):
        super().__init__()
        self.encoder = UNet_encoder(in_channels, features)
        self.decoder = UNet_decoder(1, features)

    def forward(self, flow):
        """[B,T,4,H,W] -> raw foreground logits [B,T,1,H,W]."""
        batch, time = flow.shape[:2]
        features = self.encoder(flow.flatten(0, 1))
        return self.decoder(*features).unflatten(0, (batch, time))
