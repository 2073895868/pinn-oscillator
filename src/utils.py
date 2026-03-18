import os
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "lines.linewidth": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
    }
)

METHOD_COLORS = {
    "Exact": "#111111",
    "RK4": "#1f77b4",
    "Neural ODE": "#ff7f0e",
    "PINN": "#2ca02c",
    "PINN+": "#d62728",
}

METHOD_STYLES = {
    "Exact": "-",
    "RK4": "--",
    "Neural ODE": "-.",
    "PINN": ":",
    "PINN+": "-",
}


def _plot_method_line(x, y, method_name: str, linewidth=None):
    lw = 3.0 if method_name == "Exact" else (2.6 if method_name == "PINN+" else 2.5)
    if linewidth is not None:
        lw = linewidth
    plt.plot(
        x,
        y,
        METHOD_STYLES.get(method_name, "-"),
        color=METHOD_COLORS.get(method_name, None),
        label=method_name,
        linewidth=lw,
    )


def _finalize_legend_outside():
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    plt.tight_layout(rect=[0.0, 0.0, 0.82, 1.0])


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def relative_l2_error(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    num = np.linalg.norm(y_true - y_pred)
    den = np.linalg.norm(y_true)
    return float(num / (den + 1e-12))


def mse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def plot_trajectories(
    t,
    x_true,
    x_rk4,
    x_node,
    x_pinn,
    save_path,
    x_pinn_plus=None,
):
    plt.figure(figsize=(8, 5))
    _plot_method_line(t, x_true, "Exact")
    _plot_method_line(t, x_rk4, "RK4")
    _plot_method_line(t, x_node, "Neural ODE")
    _plot_method_line(t, x_pinn, "PINN")
    if x_pinn_plus is not None:
        _plot_method_line(t, x_pinn_plus, "PINN+")
    plt.xlabel("t")
    plt.ylabel("x(t)")
    plt.title("Trajectory Comparison")
    _finalize_legend_outside()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_phase(
    v_true,
    x_true,
    v_rk4,
    x_rk4,
    v_node,
    x_node,
    v_pinn,
    x_pinn,
    save_path,
    v_pinn_plus=None,
    x_pinn_plus=None,
):
    plt.figure(figsize=(6, 6))
    _plot_method_line(x_true, v_true, "Exact")
    _plot_method_line(x_rk4, v_rk4, "RK4")
    _plot_method_line(x_node, v_node, "Neural ODE")
    _plot_method_line(x_pinn, v_pinn, "PINN")
    if x_pinn_plus is not None and v_pinn_plus is not None:
        _plot_method_line(x_pinn_plus, v_pinn_plus, "PINN+")
    plt.xlabel("x")
    plt.ylabel("v")
    plt.title("Phase Portrait")
    _finalize_legend_outside()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_error_bars(method_names, error_values, save_path, ylabel="Relative L2 Error"):
    plt.figure(figsize=(7, 5))
    pairs = sorted(zip(method_names, error_values), key=lambda x: x[1])
    names_sorted = [p[0] for p in pairs]
    values_sorted = [p[1] for p in pairs]
    bar_colors = [METHOD_COLORS.get(name, "#888888") for name in names_sorted]
    bars = plt.bar(names_sorted, values_sorted, color=bar_colors, edgecolor="#333333", linewidth=0.8)
    plt.ylabel(ylabel)
    plt.title("Method Comparison")
    plt.yscale("log")
    for bar, val in zip(bars, values_sorted):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.10,
            f"{val:.2e}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_error_over_time(t, errors_dict, save_path):
    plt.figure(figsize=(8, 5))
    for name, err in errors_dict.items():
        _plot_method_line(t, err, name)
    plt.xlabel("t")
    plt.ylabel("|x_pred - x_true|")
    plt.title("Absolute Error Over Time")
    plt.yscale("log")
    plt.ylim(bottom=1e-8)
    if "PINN" in errors_dict:
        pinn_err = np.asarray(errors_dict["PINN"])
        peak_idx = int(np.argmax(pinn_err))
        plt.scatter(
            t[peak_idx],
            max(pinn_err[peak_idx], 1e-12),
            color=METHOD_COLORS["PINN"],
            s=35,
            zorder=5,
        )
        plt.annotate(
            "PINN peak error",
            xy=(t[peak_idx], max(pinn_err[peak_idx], 1e-12)),
            xytext=(t[peak_idx] * 0.70, max(pinn_err[peak_idx], 1e-12) * 2.5),
            arrowprops={"arrowstyle": "->", "color": METHOD_COLORS["PINN"], "lw": 1.2},
            fontsize=11,
            color=METHOD_COLORS["PINN"],
        )
    if "PINN+" in errors_dict:
        pinnp_err = np.asarray(errors_dict["PINN+"])
        tail_start = int(0.75 * len(pinnp_err))
        tail_mean = float(np.mean(np.maximum(pinnp_err[tail_start:], 1e-12)))
        tail_t = float(t[tail_start])
        plt.scatter(
            tail_t,
            tail_mean,
            color=METHOD_COLORS["PINN+"],
            s=30,
            zorder=5,
        )
        plt.annotate(
            "PINN+ steady region",
            xy=(tail_t, tail_mean),
            xytext=(tail_t * 0.72, tail_mean * 2.0),
            arrowprops={"arrowstyle": "->", "color": METHOD_COLORS["PINN+"], "lw": 1.2},
            fontsize=11,
            color=METHOD_COLORS["PINN+"],
        )
    _finalize_legend_outside()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_training_loss(loss_dict, save_path, title="Training Loss Curves", lbfgs_switch_iter=None):
    plt.figure(figsize=(8, 5))
    for name, values in loss_dict.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            continue
        arr = np.maximum(arr, 1e-12)
        if "PINN+" in name:
            color = METHOD_COLORS["PINN+"]
        elif "PINN" in name:
            color = METHOD_COLORS["PINN"]
        else:
            color = "#666666"

        linestyle = "-" if "Total" in name else "--"
        plt.plot(arr, label=name, color=color, linestyle=linestyle)
    if lbfgs_switch_iter is not None:
        plt.axvline(lbfgs_switch_iter, linestyle="--", color="#666666", linewidth=1.5)
        ymax = plt.ylim()[1]
        plt.text(
            lbfgs_switch_iter + 10,
            ymax / 3.0,
            "L-BFGS switch",
            color="#555555",
            fontsize=11,
        )
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss (log scale)")
    plt.title(title)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_energy_over_time(t, energy_dict, save_path):
    plt.figure(figsize=(8, 5))
    for name, energy in energy_dict.items():
        _plot_method_line(t, energy, name)
    plt.xlabel("t")
    plt.ylabel("E(t) = 0.5 * (x^2 + v^2)")
    plt.title("Energy Over Time")
    _finalize_legend_outside()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_residual_over_time(t, residual_dict, save_path):
    plt.figure(figsize=(8, 5))
    for name, residual in residual_dict.items():
        _plot_method_line(t, np.abs(residual), name)
    plt.xlabel("t")
    plt.ylabel("|x'' + 2*xi*x' + x|")
    plt.title("Physics Residual Over Time")
    plt.yscale("log")
    plt.ylim(bottom=1e-9)
    _finalize_legend_outside()
    plt.figtext(
        0.02,
        0.01,
        "Note: RK4 residual is near numerical precision baseline.",
        fontsize=10,
        color="#444444",
    )
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_error_histogram(errors_dict, save_path, bins=40):
    names = list(errors_dict.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), sharey=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        err = errors_dict[name]
        ax.hist(
            err,
            bins=bins,
            alpha=0.40,
            density=True,
            color=METHOD_COLORS.get(name, None),
            edgecolor="#333333",
            linewidth=0.6,
        )
        ax.set_title(name)
        ax.set_xlabel("Absolute Error")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Density")
    fig.suptitle("Error Distribution Histogram", y=1.02)
    fig.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
