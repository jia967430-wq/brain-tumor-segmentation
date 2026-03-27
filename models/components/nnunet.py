import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm="instance"):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        if norm == "batch":
            self.norm1 = nn.BatchNorm3d(out_channels)
            self.norm2 = nn.BatchNorm3d(out_channels)
        else:
            self.norm1 = nn.InstanceNorm3d(out_channels)
            self.norm2 = nn.InstanceNorm3d(out_channels)
        self.act = nn.LeakyReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.InstanceNorm3d(channels)
        self.act = nn.LeakyReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x + residual
        x = self.act(x)
        return x


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        self.conv = ConvBlock(in_channels, out_channels)
    
    def forward(self, x):
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, 2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class nnUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_filters=32, deep_supervision=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deep_supervision = deep_supervision
        
        # Encoder
        self.enc1 = ConvBlock(in_channels, base_filters)
        self.enc2 = DownBlock(base_filters, base_filters * 2)
        self.enc3 = DownBlock(base_filters * 2, base_filters * 4)
        self.enc4 = DownBlock(base_filters * 4, base_filters * 8)
        
        # Bottleneck
        self.bottleneck = ResidualBlock(base_filters * 8)
        
        # Decoder
        self.dec4 = UpBlock(base_filters * 8, base_filters * 4)
        self.dec3 = UpBlock(base_filters * 4, base_filters * 2)
        self.dec2 = UpBlock(base_filters * 2, base_filters)
        
        # Output
        self.output = nn.Conv3d(base_filters, out_channels, 1)
        
        # Deep supervision
        if deep_supervision:
            self.ds4 = nn.Conv3d(base_filters * 4, out_channels, 1)
            self.ds3 = nn.Conv3d(base_filters * 2, out_channels, 1)
            self.ds2 = nn.Conv3d(base_filters, out_channels, 1)
            self.ds1 = nn.Conv3d(base_filters, out_channels, 1)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Bottleneck
        b = self.bottleneck(e4)
        
        # Decoder
        d4 = self.dec4(b, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        
        # Main output
        out = self.output(d2)
        
        if self.deep_supervision:
            ds4 = self.ds4(d4)
            ds3 = self.ds3(d3)
            ds2 = self.ds2(d2)
            return [out, ds4, ds3, ds2]
        
        return out


class AttentionBlock(nn.Module):
    def __init__(self, in_channels, gate_channels):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(in_channels, gate_channels, 1),
            nn.BatchNorm3d(gate_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(gate_channels, in_channels, 1),
            nn.BatchNorm3d(in_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv3d(in_channels, 1, 1),
            nn.BatchNorm3d(1),
            nn.Sigmoid()
        )
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.act(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class nnUNetWithAttention(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_filters=32, deep_supervision=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Encoder
        self.enc1 = ConvBlock(in_channels, base_filters)
        self.enc2 = DownBlock(base_filters, base_filters * 2)
        self.enc3 = DownBlock(base_filters * 2, base_filters * 4)
        self.enc4 = DownBlock(base_filters * 4, base_filters * 8)
        
        # Bottleneck
        self.bottleneck = ResidualBlock(base_filters * 8)
        
        # Decoder with attention
        self.dec4 = UpBlock(base_filters * 8, base_filters * 4)
        self.att4 = AttentionBlock(base_filters * 4, base_filters * 8)
        self.dec3 = UpBlock(base_filters * 4, base_filters * 2)
        self.att3 = AttentionBlock(base_filters * 2, base_filters * 4)
        self.dec2 = UpBlock(base_filters * 2, base_filters)
        self.att2 = AttentionBlock(base_filters, base_filters * 2)
        
        self.output = nn.Conv3d(base_filters, out_channels, 1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        b = self.bottleneck(e4)
        
        d4 = self.dec4(b, e3)
        d4 = self.att4(d4, e3)
        d3 = self.dec3(d4, e2)
        d3 = self.att3(d3, e2)
        d2 = self.dec2(d3, e1)
        d2 = self.att2(d2, e1)
        
        return self.output(d2)


if __name__ == "__main__":
    model = nnUNet(in_channels=4, out_channels=3, base_filters=32)
    x = torch.randn(1, 4, 128, 128, 128)
    out = model(x)
    print(f"Output shape: {out.shape}")
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
