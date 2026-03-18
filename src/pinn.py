import numpy as np
import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    Learns x(t) directly for the harmonic oscillator:
        x''(t) + x(t) = 0
    """

    def __init__(self, hidden_dim=32, num_hidden_layers=3):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, 1)]
        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t):
        return self.net(t)


class FCNet(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=4):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, 1)]
        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t):
        return self.net(t)


class HardConstrainedPINN(nn.Module):
    """
    Hard-constrained PINN using ansatz:
        x(t_hat) = x0 + T*t_hat*v0 + t_hat^2 * N_theta(t_hat)
    where t_hat in [0, 1], T is the physical time scale.
    """

    def __init__(self, base_net: nn.Module, x0: float, v0: float, time_scale: float):
        super().__init__()
        self.base_net = base_net
        self.x0 = float(x0)
        self.v0 = float(v0)
        self.time_scale = float(time_scale)

    def forward(self, t_hat):
        z = self.time_scale * t_hat
        # Smooth hard-constraint ansatz:
        # x(0)=x0, dx/dz(0)=v0 guaranteed by construction.
        return self.x0 + (1.0 - torch.exp(-z)) * self.v0 + (t_hat**2) * self.base_net(t_hat)


def grad(outputs, inputs):
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def train_pinn(
    t_train,
    x_train,
    n_collocation=200,
    n_iters=3000,
    lr=1e-3,
    lambda_phys=1.0,
    lambda_ic=10.0,
    damping=0.0,
    x0=1.0,
    v0=0.0,
    device="cpu",
    return_history=False,
):
    """
    Soft-constrained PINN for:
        x'' + 2*damping*x' + x = 0
    """
    model = PINN(hidden_dim=32, num_hidden_layers=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t_data = torch.tensor(
        t_train.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True
    )
    x_data = torch.tensor(x_train.reshape(-1, 1), dtype=torch.float32, device=device)

    # Collocation points in the training interval
    t_min = float(np.min(t_train))
    t_max = float(np.max(t_train))
    t_f = torch.linspace(t_min, t_max, n_collocation, device=device).view(-1, 1)
    t_f.requires_grad_(True)

    # Initial condition point
    t0 = torch.tensor([[0.0]], dtype=torch.float32, device=device, requires_grad=True)
    x0_true = torch.tensor([[x0]], dtype=torch.float32, device=device)
    v0_true = torch.tensor([[v0]], dtype=torch.float32, device=device)

    mse = nn.MSELoss()
    history = {
        "total": [],
        "data": [],
        "phys": [],
        "ic": [],
    }

    for itr in range(1, n_iters + 1):
        optimizer.zero_grad()

        # Data loss
        x_pred_data = model(t_data)
        loss_data = mse(x_pred_data, x_data)

        # Physics loss: x'' + 2*damping*x' + x = 0
        x_f = model(t_f)
        x_t = grad(x_f, t_f)
        x_tt = grad(x_t, t_f)
        residual = x_tt + 2.0 * damping * x_t + x_f
        loss_phys = torch.mean(residual**2)

        # Initial condition loss
        x0_pred = model(t0)
        v0_pred = grad(x0_pred, t0)
        loss_ic = mse(x0_pred, x0_true) + mse(v0_pred, v0_true)

        loss = loss_data + lambda_phys * loss_phys + lambda_ic * loss_ic
        loss.backward()
        optimizer.step()
        history["total"].append(float(loss.item()))
        history["data"].append(float(loss_data.item()))
        history["phys"].append(float(loss_phys.item()))
        history["ic"].append(float(loss_ic.item()))

        if itr % 500 == 0 or itr == 1:
            print(
                f"[PINN] Iter {itr:04d} | "
                f"Total = {loss.item():.6e} | "
                f"Data = {loss_data.item():.6e} | "
                f"Phys = {loss_phys.item():.6e} | "
                f"IC = {loss_ic.item():.6e}"
            )

    if return_history:
        return model, history
    return model


def predict_pinn(model, t_eval, device="cpu"):
    """
    Returns:
        x_pred: shape (N,)
        v_pred: shape (N,) where v = x'(t)
    """
    t = torch.tensor(
        t_eval.reshape(-1, 1), dtype=torch.float32, device=device, requires_grad=True
    )
    x = model(t)
    v = grad(x, t)

    x_np = x.detach().cpu().numpy().flatten()
    v_np = v.detach().cpu().numpy().flatten()
    return x_np, v_np


def train_pinn_hard_constraint(
    t_train,
    x_train,
    damping=0.1,
    x0=0.7,
    v0=1.2,
    time_scale=20.0,
    n_collocation=400,
    adam_iters=800,
    adam_lr=1e-3,
    lbfgs_iters=250,
    lambda_data=10.0,
    lambda_phys=1.0,
    hidden_dim=64,
    num_layers=4,
    device="cpu",
    return_history=False,
):
    """
    Hard-constrained PINN with normalized time t_hat in [0,1]:
        x'' + 2*damping*x' + x = 0
    transformed to:
        x_tthatt + 2*damping*T*x_that + T^2*x = 0
    """
    t_train = np.asarray(t_train, dtype=np.float32)
    x_train = np.asarray(x_train, dtype=np.float32)
    t0 = float(np.min(t_train))
    t_hat_train = ((t_train - t0) / time_scale).reshape(-1, 1)

    t_data = torch.tensor(t_hat_train, dtype=torch.float32, device=device, requires_grad=True)
    x_data = torch.tensor(x_train.reshape(-1, 1), dtype=torch.float32, device=device)
    t_f = torch.linspace(0.0, 1.0, n_collocation, device=device).view(-1, 1)
    t_f.requires_grad_(True)

    base = FCNet(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    model = HardConstrainedPINN(base, x0=x0, v0=v0, time_scale=time_scale).to(device)
    mse = nn.MSELoss()
    history = {
        "total": [],
        "data": [],
        "phys": [],
    }

    def build_loss():
        x_pred_data = model(t_data)
        loss_data = mse(x_pred_data, x_data)

        x_f = model(t_f)
        x_t_hat = grad(x_f, t_f)
        x_tt_hat = grad(x_t_hat, t_f)
        # Numerically stable equivalent form of:
        # x_tt_hat + 2*damping*T*x_t_hat + T^2*x = 0
        residual = (
            x_tt_hat / (time_scale**2)
            + 2.0 * damping * x_t_hat / time_scale
            + x_f
        )
        loss_phys = torch.mean(residual**2)
        total = lambda_data * loss_data + lambda_phys * loss_phys
        return total, loss_data, loss_phys

    optimizer_adam = torch.optim.Adam(model.parameters(), lr=adam_lr)
    for itr in range(1, adam_iters + 1):
        optimizer_adam.zero_grad()
        loss, loss_data, loss_phys = build_loss()
        loss.backward()
        optimizer_adam.step()
        history["total"].append(float(loss.item()))
        history["data"].append(float(loss_data.item()))
        history["phys"].append(float(loss_phys.item()))

        if itr % 200 == 0 or itr == 1:
            print(
                f"[PINN+ Adam] Iter {itr:04d} | "
                f"Total = {loss.item():.6e} | "
                f"Data = {loss_data.item():.6e} | "
                f"Phys = {loss_phys.item():.6e}"
            )

    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=lbfgs_iters,
        line_search_fn="strong_wolfe",
    )
    lbfgs_counter = [0]

    def closure():
        optimizer_lbfgs.zero_grad()
        loss, loss_data, loss_phys = build_loss()
        loss.backward()
        history["total"].append(float(loss.item()))
        history["data"].append(float(loss_data.item()))
        history["phys"].append(float(loss_phys.item()))
        if lbfgs_counter[0] % 50 == 0:
            print(
                f"[PINN+ L-BFGS] Iter {lbfgs_counter[0]:04d} | "
                f"Total = {loss.item():.6e} | "
                f"Data = {loss_data.item():.6e} | "
                f"Phys = {loss_phys.item():.6e}"
            )
        lbfgs_counter[0] += 1
        return loss

    optimizer_lbfgs.step(closure)
    if return_history:
        return model, history
    return model


def predict_pinn_hard_constraint(model, t_eval, time_scale=20.0, device="cpu"):
    """
    Returns:
        x_pred: shape (N,)
        v_pred: shape (N,) in physical time
    """
    t_eval = np.asarray(t_eval, dtype=np.float32)
    t_hat = (t_eval / time_scale).reshape(-1, 1)
    t = torch.tensor(t_hat, dtype=torch.float32, device=device, requires_grad=True)
    x = model(t)
    dx_dt_hat = grad(x, t)
    v = dx_dt_hat / time_scale

    x_np = x.detach().cpu().numpy().flatten()
    v_np = v.detach().cpu().numpy().flatten()
    return x_np, v_np
