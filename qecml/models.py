"""Neural decoders: MLP on the flat syndrome, 3D CNN on the (time, y, x) detector grid."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in, hidden=128, depth=3, dropout=0.0):
        super().__init__()
        layers, w = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(w, hidden), nn.ReLU(), nn.Dropout(dropout)]
            w = hidden
        layers.append(nn.Linear(w, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN(nn.Module):
    """Scatters detectors onto a dense 3D grid, applies Conv3d layers, then a dense head.

    The head is not globally pooled: whether an error chain crosses the code is a
    position-dependent question (boundaries matter), so spatial layout is kept.
    """

    def __init__(self, grid_idx, grid_shape, channels=(16, 32), hidden=128, dropout=0.0):
        super().__init__()
        T, H, W = grid_shape
        self.grid_shape = tuple(grid_shape)
        flat = torch.as_tensor(grid_idx[:, 0] * H * W + grid_idx[:, 1] * W + grid_idx[:, 2])
        self.register_buffer("flat_idx", flat.long())
        convs, c_in = [], 1
        for c in channels:
            convs += [nn.Conv3d(c_in, c, kernel_size=3, padding=1), nn.ReLU()]
            c_in = c
        self.convs = nn.Sequential(*convs)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * T * H * W, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        T, H, W = self.grid_shape
        g = x.new_zeros(x.shape[0], T * H * W)
        g[:, self.flat_idx] = x
        return self.head(self.convs(g.view(-1, 1, T, H, W))).squeeze(-1)


def build(kind, n_det, grid, params):
    if kind == "mlp":
        return MLP(n_det, params["hidden"], params["depth"], params.get("dropout", 0.0))
    if kind == "cnn":
        idx, shape = grid
        return CNN(idx, shape, tuple(params["channels"]), params["hidden"], params.get("dropout", 0.0))
    raise ValueError(kind)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
