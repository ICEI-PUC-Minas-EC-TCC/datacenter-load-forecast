"""Redes neurais para previsão de séries temporais: DLinear, TCN e N-BEATSx.

Interface comum: cada modelo recebe janelas de lookback multivariadas (CPU mais
exógenas) e prevê a CPU h passos à frente. O treino é determinístico (sementes
fixas), usa CUDA quando disponível e para cedo por validação. As funções de alto
nível recebem as tabelas supervisionadas já cortadas e devolvem o vetor de
previsões no teste, para encaixar no mesmo protocolo dos demais modelos.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch é dependência opcional
    TORCH_AVAILABLE = False


def _device() -> "torch.device":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Arquiteturas                                                                #
# --------------------------------------------------------------------------- #
if TORCH_AVAILABLE:

    class DLinear(nn.Module):
        """Decomposição em tendência e sazonal, cada uma com projeção linear.

        Baseado em Zeng et al. (2023). Simples e forte em muitas séries.
        """

        def __init__(self, lookback: int, n_features: int, kernel: int = 25):
            super().__init__()
            self.kernel = min(kernel, lookback if lookback % 2 == 1 else lookback - 1)
            if self.kernel < 3:
                self.kernel = 3
            self.trend = nn.Linear(lookback * n_features, 1)
            self.seasonal = nn.Linear(lookback * n_features, 1)

        def _moving_avg(self, x: "torch.Tensor") -> "torch.Tensor":
            pad = self.kernel // 2
            xt = x.transpose(1, 2)
            xt = nn.functional.pad(xt, (pad, pad), mode="replicate")
            trend = nn.functional.avg_pool1d(xt, kernel_size=self.kernel, stride=1)
            return trend.transpose(1, 2)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            trend = self._moving_avg(x)
            seasonal = x - trend
            b = x.shape[0]
            out = self.trend(trend.reshape(b, -1)) + self.seasonal(seasonal.reshape(b, -1))
            return out.squeeze(-1)

    class _Chomp(nn.Module):
        def __init__(self, chomp: int):
            super().__init__()
            self.chomp = chomp

        def forward(self, x):
            return x[:, :, : -self.chomp].contiguous() if self.chomp > 0 else x

    class TCN(nn.Module):
        """Rede convolucional temporal com convoluções causais dilatadas."""

        def __init__(self, n_features: int, channels: int = 32, levels: int = 4, kernel: int = 3):
            super().__init__()
            layers = []
            in_ch = n_features
            for i in range(levels):
                dilation = 2**i
                pad = (kernel - 1) * dilation
                layers += [
                    nn.Conv1d(in_ch, channels, kernel, padding=pad, dilation=dilation),
                    _Chomp(pad),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                ]
                in_ch = channels
            self.network = nn.Sequential(*layers)
            self.head = nn.Linear(channels, 1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            y = self.network(x.transpose(1, 2))
            return self.head(y[:, :, -1]).squeeze(-1)

    class NBeatsX(nn.Module):
        """N-BEATSx: blocos totalmente conectados com conexão residual.

        Versão enxuta com blocos genéricos sobre o lookback achatado (CPU mais
        exógenas), adequada a séries agregadas de datacenter.
        """

        def __init__(self, lookback: int, n_features: int, width: int = 256, blocks: int = 3):
            super().__init__()
            self.input_dim = lookback * n_features
            self.blocks = nn.ModuleList()
            for _ in range(blocks):
                self.blocks.append(
                    nn.Sequential(
                        nn.Linear(self.input_dim, width),
                        nn.ReLU(),
                        nn.Linear(width, width),
                        nn.ReLU(),
                        nn.Linear(width, self.input_dim + 1),
                    )
                )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            residual = x.reshape(x.shape[0], -1)
            forecast = torch.zeros(x.shape[0], device=x.device)
            for block in self.blocks:
                out = block(residual)
                backcast, step = out[:, : self.input_dim], out[:, self.input_dim]
                residual = residual - backcast
                forecast = forecast + step
            return forecast


# --------------------------------------------------------------------------- #
# Treino e previsão                                                            #
# --------------------------------------------------------------------------- #
def _build_model(name: str, lookback: int, n_features: int):
    if name == "dlinear":
        return DLinear(lookback, n_features)
    if name == "tcn":
        return TCN(n_features)
    if name == "nbeatsx":
        return NBeatsX(lookback, n_features)
    raise ValueError(f"Modelo neural desconhecido: {name}")


def train_predict_neural(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    epochs: int = 120,
    patience: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> np.ndarray:
    """Treina uma rede com janelas (amostras, lookback, features) e prevê o teste.

    x_* têm forma (n, lookback, n_features); y_* têm forma (n,). Padroniza pelas
    estatísticas do treino, usa parada antecipada pela validação e devolve as
    previsões no teste em escala original.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch não está instalado; instale o extra 'nn'.")
    set_seed(seed)
    device = _device()

    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0) + 1e-8
    y_mean = float(y_train.mean())
    y_std = float(y_train.std() + 1e-8)

    def prep_x(x):
        return torch.tensor((x - mean) / std, dtype=torch.float32)

    def prep_y(y):
        return torch.tensor((y - y_mean) / y_std, dtype=torch.float32)

    train_ds = TensorDataset(prep_x(x_train), prep_y(y_train))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    xv = prep_x(x_val).to(device)
    yv = prep_y(y_val).to(device)
    xt = prep_x(x_test).to(device)

    model = _build_model(name, x_train.shape[1], x_train.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.L1Loss()

    best_state = None
    best_val = float("inf")
    waited = 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv), yv).item())
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(xt).cpu().numpy()
    return pred * y_std + y_mean
