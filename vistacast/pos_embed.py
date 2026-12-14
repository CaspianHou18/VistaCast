import torch
import torch.nn as nn
import torch_harmonics as th


class SphericalPositionalEmbedding(nn.Module):
    """Additive geometry-aware positional embedding for (B, C, H, W) maps.

    Builds smooth Fourier features from the selected lat/lon grid (latitude
    absolute, longitude periodic) and projects them to ``embed_dim`` with a
    zero-initialized 1x1 conv, so it contributes nothing at initialization.
    """

    def __init__(self, embed_dim: int, num_bands: int = 4, grid: str = "equiangular"):
        super().__init__()
        self.num_bands = int(num_bands)
        self.grid = str(grid)
        self.proj = nn.Conv2d(1 + 4 * self.num_bands, embed_dim, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.register_buffer("_feature_grid", None, persistent=False)

    def _features(self, height: int, width: int, device) -> torch.Tensor:
        if (
            self._feature_grid is not None
            and self._feature_grid.shape[-2:] == (height, width)
            and self._feature_grid.device == device
        ):
            return self._feature_grid

        if self.grid == "legendre-gauss":
            cost, _ = th.quadrature.legendre_gauss_weights(height, -1.0, 1.0)
            lat = -torch.asin(cost.to(device=device, dtype=torch.float32)).view(height, 1)
            lat_deg = torch.rad2deg(lat).flatten()
        elif self.grid == "equiangular":
            lat_deg = torch.linspace(90.0, -90.0, height, device=device)
            lat = torch.deg2rad(lat_deg).view(height, 1)
        else:
            raise ValueError(f"Unknown spherical positional grid '{self.grid}'")
        lon = torch.deg2rad(torch.linspace(0.0, 360.0, width + 1, device=device)[:width]).view(1, width)
        feats = [(lat_deg / 90.0).view(height, 1).expand(height, width)]
        for k in range(1, self.num_bands + 1):
            feats += [torch.sin(k * lat).expand(height, width), torch.cos(k * lat).expand(height, width)]
            feats += [torch.sin(k * lon).expand(height, width), torch.cos(k * lon).expand(height, width)]
        self._feature_grid = torch.stack(feats).unsqueeze(0)
        return self._feature_grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        field = self.proj(self._features(x.shape[-2], x.shape[-1], x.device))
        return x + field.to(dtype=x.dtype)
