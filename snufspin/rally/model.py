from torch import nn


class Temporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.ff = nn.Sequential(nn.GELU(), nn.Dropout(0.12), nn.Linear(width, width))

    def forward(self, x, mask=None):
        h = self.norm(x)
        if mask is not None:
            h = h.masked_fill(~mask[..., None], 0)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return x + self.ff(h)
