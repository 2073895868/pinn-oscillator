import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint


class ODEFunc(nn.Module):
    """
    Learns dy/dt = f_theta(y), where y = [x, v]
    """

    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t, y):
        return self.net(y)


def train_neural_ode(t_train, y_train, n_iters=1000, lr=1e-2, device="cpu"):
    """
    Args:
        t_train: numpy array, shape (N,)
        y_train: numpy array, shape (N,2)
    Returns:
        model, y_pred_np
    """
    t = torch.tensor(t_train, dtype=torch.float32, device=device)
    y_true = torch.tensor(y_train, dtype=torch.float32, device=device)
    y0 = y_true[0]

    func = ODEFunc(hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(func.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for itr in range(1, n_iters + 1):
        optimizer.zero_grad()
        y_pred = odeint(func, y0, t, method="rk4")  # shape (N,2)
        loss = loss_fn(y_pred, y_true)
        loss.backward()
        optimizer.step()

        if itr % 200 == 0 or itr == 1:
            print(f"[Neural ODE] Iter {itr:04d} | Loss = {loss.item():.6e}")

    with torch.no_grad():
        y_pred = odeint(func, y0, t, method="rk4")
    return func, y_pred.detach().cpu().numpy()
