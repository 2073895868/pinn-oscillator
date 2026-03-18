import os
import sys
import numpy as np
import torch

# Allow imports from src/
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from data import make_dataset
from rk4_solver import solve_rk4, damped_harmonic_oscillator_rhs
from neural_ode import train_neural_ode
from pinn import (
    train_pinn,
    predict_pinn,
    train_pinn_hard_constraint,
    predict_pinn_hard_constraint,
)
from utils import (
    ensure_dir,
    relative_l2_error,
    mse,
    plot_trajectories,
    plot_phase,
    plot_error_bars,
    plot_error_over_time,
    plot_training_loss,
    plot_energy_over_time,
    plot_residual_over_time,
    plot_error_histogram,
)


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    figures_dir = os.path.join(PROJECT_ROOT, "figures")
    ensure_dir(figures_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    damping = 0.1
    x0 = 0.7
    v0 = 1.2
    t0, t1 = 0.0, 20.0
    time_scale = t1 - t0

    # 1. Build dataset
    t, y_true = make_dataset(
        t0=t0,
        t1=t1,
        n_points=200,
        damping=damping,
        x0=x0,
        v0=v0,
    )
    x_true = y_true[:, 0]
    v_true = y_true[:, 1]

    # 2. RK4 baseline
    y0 = np.array([x0, v0], dtype=np.float64)
    rhs = lambda time, y: damped_harmonic_oscillator_rhs(time, y, damping=damping)
    y_rk4 = solve_rk4(rhs, y0, t)
    x_rk4 = y_rk4[:, 0]
    v_rk4 = y_rk4[:, 1]

    # 3. Neural ODE
    _, y_node = train_neural_ode(
        t_train=t,
        y_train=y_true,
        n_iters=800,
        lr=1e-2,
        device=device,
    )
    x_node = y_node[:, 0]
    v_node = y_node[:, 1]

    # 4. PINN
    # Use sparse data points to show PINN still works with physics guidance
    sparse_idx = np.linspace(0, len(t) - 1, 25, dtype=int)
    t_sparse = t[sparse_idx]
    x_sparse = x_true[sparse_idx]

    pinn_model, pinn_history = train_pinn(
        t_train=t_sparse,
        x_train=x_sparse,
        n_collocation=200,
        n_iters=2000,
        lr=1e-3,
        lambda_phys=1.0,
        lambda_ic=10.0,
        damping=damping,
        x0=x0,
        v0=v0,
        device=device,
        return_history=True,
    )
    x_pinn, v_pinn = predict_pinn(pinn_model, t, device=device)

    # 5. PINN+ (hard constraints + normalized time + Adam -> L-BFGS)
    pinn_plus_model, pinn_plus_history = train_pinn_hard_constraint(
        t_train=t_sparse,
        x_train=x_sparse,
        damping=damping,
        x0=x0,
        v0=v0,
        time_scale=time_scale,
        n_collocation=300,
        adam_iters=1000,
        adam_lr=1e-3,
        lbfgs_iters=300,
        lambda_data=10.0,
        lambda_phys=1.0,
        hidden_dim=64,
        num_layers=4,
        device=device,
        return_history=True,
    )
    x_pinn_plus, v_pinn_plus = predict_pinn_hard_constraint(
        pinn_plus_model, t, time_scale=time_scale, device=device
    )

    # 6. Metrics
    methods = ["RK4", "Neural ODE", "PINN", "PINN+"]
    rel_errors = [
        relative_l2_error(x_true, x_rk4),
        relative_l2_error(x_true, x_node),
        relative_l2_error(x_true, x_pinn),
        relative_l2_error(x_true, x_pinn_plus),
    ]
    mses = [
        mse(x_true, x_rk4),
        mse(x_true, x_node),
        mse(x_true, x_pinn),
        mse(x_true, x_pinn_plus),
    ]

    print("\n=== Results on x(t) ===")
    for name, err, m in zip(methods, rel_errors, mses):
        print(f"{name:10s} | Relative L2 Error = {err:.6e} | MSE = {m:.6e}")

    # 7. Plots (existing)
    plot_trajectories(
        t=t,
        x_true=x_true,
        x_rk4=x_rk4,
        x_node=x_node,
        x_pinn=x_pinn,
        save_path=os.path.join(figures_dir, "trajectory_comparison.png"),
        x_pinn_plus=x_pinn_plus,
    )

    plot_phase(
        v_true=v_true,
        x_true=x_true,
        v_rk4=v_rk4,
        x_rk4=x_rk4,
        v_node=v_node,
        x_node=x_node,
        v_pinn=v_pinn,
        x_pinn=x_pinn,
        save_path=os.path.join(figures_dir, "phase_portrait.png"),
        v_pinn_plus=v_pinn_plus,
        x_pinn_plus=x_pinn_plus,
    )

    plot_error_bars(
        method_names=methods,
        error_values=rel_errors,
        save_path=os.path.join(figures_dir, "relative_l2_error.png"),
        ylabel="Relative L2 Error (x only)",
    )

    # 8. Plots (new, high-value diagnostics)
    abs_errors = {
        "RK4": np.abs(x_rk4 - x_true),
        "Neural ODE": np.abs(x_node - x_true),
        "PINN": np.abs(x_pinn - x_true),
        "PINN+": np.abs(x_pinn_plus - x_true),
    }
    plot_error_over_time(
        t=t,
        errors_dict=abs_errors,
        save_path=os.path.join(figures_dir, "error_over_time.png"),
    )

    plot_training_loss(
        loss_dict={
            "PINN Total": pinn_history["total"],
            "PINN+ Total": pinn_plus_history["total"],
        },
        save_path=os.path.join(figures_dir, "training_loss_total.png"),
        title="Total Loss Curves",
        lbfgs_switch_iter=1000,
    )

    plot_training_loss(
        loss_dict={
            "PINN Phys": pinn_history["phys"],
            "PINN+ Phys": pinn_plus_history["phys"],
        },
        save_path=os.path.join(figures_dir, "training_loss_physics.png"),
        title="Physics Loss Curves",
        lbfgs_switch_iter=1000,
    )

    energies = {
        "Exact": 0.5 * (x_true**2 + v_true**2),
        "RK4": 0.5 * (x_rk4**2 + v_rk4**2),
        "Neural ODE": 0.5 * (x_node**2 + v_node**2),
        "PINN": 0.5 * (x_pinn**2 + v_pinn**2),
        "PINN+": 0.5 * (x_pinn_plus**2 + v_pinn_plus**2),
    }
    plot_energy_over_time(
        t=t,
        energy_dict=energies,
        save_path=os.path.join(figures_dir, "energy_over_time.png"),
    )

    dt = t[1] - t[0]
    dv_rk4 = np.gradient(v_rk4, dt)
    dv_node = np.gradient(v_node, dt)
    dv_pinn = np.gradient(v_pinn, dt)
    dv_pinn_plus = np.gradient(v_pinn_plus, dt)
    residuals = {
        "RK4": dv_rk4 + 2.0 * damping * v_rk4 + x_rk4,
        "Neural ODE": dv_node + 2.0 * damping * v_node + x_node,
        "PINN": dv_pinn + 2.0 * damping * v_pinn + x_pinn,
        "PINN+": dv_pinn_plus + 2.0 * damping * v_pinn_plus + x_pinn_plus,
    }
    plot_residual_over_time(
        t=t,
        residual_dict=residuals,
        save_path=os.path.join(figures_dir, "residual_over_time.png"),
    )

    plot_error_histogram(
        errors_dict={
            "PINN": abs_errors["PINN"],
            "PINN+": abs_errors["PINN+"],
            "Neural ODE": abs_errors["Neural ODE"],
        },
        save_path=os.path.join(figures_dir, "error_histogram.png"),
        bins=40,
    )

    print(f"\nSaved figures to: {figures_dir}")


if __name__ == "__main__":
    main()
