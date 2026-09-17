import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, padding_mode="reflect", use_act=True, is_deconv=False, **kwargs):
        super().__init__()
        self.use_act = use_act
        self.relu = nn.ReLU(inplace=True)

        if is_deconv:
            # Extract padding specifically for ConvTranspose2d to avoid passing it twice via **kwargs
            padding = kwargs.pop("padding", 0)
            self.conv = nn.Sequential(
                nn.ConvTranspose2d(in_channels, out_channels, **kwargs, padding=padding),
                nn.InstanceNorm2d(out_channels),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, **kwargs, padding_mode=padding_mode),
                nn.InstanceNorm2d(out_channels),
            )

    def forward(self, x):
        if self.use_act:
            return self.relu(self.conv(x))
        else:
            return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels, kernel_size=3, padding=1, use_act=True),
            ConvBlock(channels, channels, kernel_size=3, padding=1, use_act=False),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, img_channels, num_features=64, num_residuals=9):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(img_channels, num_features, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
            nn.ReLU(inplace=True),
        )
        self.down_blocks = nn.ModuleList(
            [
                ConvBlock(num_features, num_features * 2, kernel_size=3, stride=2, padding=1),
                ConvBlock(num_features * 2, num_features * 4, kernel_size=3, stride=2, padding=1),
            ]
        )
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(num_features * 4) for _ in range(num_residuals)]
        )
        self.up_blocks = nn.ModuleList(
            [
                # First block: 256 -> 128 channels
                ConvBlock(num_features * 4, num_features * 2, is_deconv=True, kernel_size=3, stride=2, padding=1, output_padding=1),
                # Second block: 128 -> 64 channels
                ConvBlock(num_features * 2, num_features * 1, is_deconv=True, kernel_size=3, stride=2, padding=1, output_padding=1),
            ]
        )
        self.last = nn.Conv2d(
            num_features * 1, img_channels, kernel_size=7, stride=1, padding=3, padding_mode="reflect"
        )

    def forward(self, x):
        x = self.initial(x)
        for layer in self.down_blocks:
            x = layer(x)
        x = self.residual_blocks(x)
        for layer in self.up_blocks:
            x = layer(x)
        return torch.tanh(self.last(x))


def test():
    img_channels = 3
    img_size = 256
    x = torch.randn((2, img_channels, img_size, img_size))
    gen = Generator(img_channels, num_residuals=9)
    print(gen(x).shape)  # Expected: torch.Size([2, 3, 256, 256])


if __name__ == "__main__":
    test()
