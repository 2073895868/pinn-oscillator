# Solving a Damped Harmonic Oscillator with RK4, Neural ODEs, and Physics-Informed Neural Networks

**Guoyu Qiao**  
**NetID:** MVB8986  
**Date:** March 2026

This project compares four approaches for solving a damped harmonic oscillator:

- RK4 (classical numerical solver)
- Neural ODE (data-driven dynamics learning)
- PINN (soft-constrained baseline)
- PINN+ (improved PINN with hard constraints and better optimization)

## Introduction

Differential equations are fundamental tools for modeling physical systems. Classical numerical solvers such as the fourth-order Runge-Kutta (RK4) method provide highly accurate solutions when the governing equations are known. Learning-based approaches such as Neural ODEs and Physics-Informed Neural Networks (PINNs) provide flexible alternatives in scientific machine learning.

Neural ODEs learn continuous-time dynamics directly from data, while PINNs embed governing equations in the loss function. Standard PINNs can suffer from optimization instability and poor long-time accuracy. This project compares RK4, Neural ODE, vanilla PINN, and an improved PINN (PINN+) on a damped harmonic oscillator, focusing on accuracy, error behavior, and training stability.

## Problem Setup

We consider:

\[
\frac{d^2 x}{dz^2} + 2 \xi \frac{dx}{dz} + x = 0
\]

with initial conditions:

\[
x(0)=0.7, \quad \dot{x}(0)=1.2
\]

and damping ratio \(\xi = 0.1\), over \(z \in [0,20]\).

## Method

### RK4
The second-order ODE is rewritten as a first-order system and solved with fourth-order Runge-Kutta as a high-accuracy baseline.

### Neural ODE
The dynamics are modeled as:

\[
\frac{dy}{dz} = f_\theta(y), \quad y=[x,v]
\]

where \(f_\theta\) is a neural network trained from trajectory data.

### PINN (Vanilla)
A neural network \(x_\theta(z)\) is trained by minimizing:

\[
R(z)=x_\theta''(z)+2\xi x_\theta'(z)+x_\theta(z)
\]

with data loss and soft initial-condition penalties.

### PINN+ (Improved)
Two key improvements are used:

1. **Domain rescaling:** \(z = 20t\), with \(t \in [0,1]\), for better gradient stability.
2. **Hard initial-condition constraints:** ansatz

\[
x(t)=x_0 + 20t v_0 + t^2 f_\theta(t)
\]

plus two-stage optimization (**Adam** warm-up, then **L-BFGS** refinement).

## Quantitative Results

| Method | Relative L2 Error |
|---|---:|
| RK4 | 5.10e-06 |
| Neural ODE | 4.22e-02 |
| PINN+ | 4.90e-02 |
| PINN | 4.60e-01 |

**Takeaway:** RK4 is most accurate; Neural ODE and PINN+ are comparable; vanilla PINN is significantly worse.

## Figures

### Trajectory and Phase Behavior

**Trajectory comparison**

![Trajectory Comparison](figures/trajectory_comparison.png)

**Phase portrait**

![Phase Portrait](figures/phase_portrait.png)

### Error and Stability Diagnostics

**Relative L2 error bar chart**

![Relative L2 Error](figures/relative_l2_error.png)

**Absolute error over time**

![Absolute Error Over Time](figures/error_over_time.png)

**Error histogram**

![Error Histogram](figures/error_histogram.png)

### Physics and Training Diagnostics

**Energy over time**

![Energy Over Time](figures/energy_over_time.png)

**Physics residual over time**

![Residual Over Time](figures/residual_over_time.png)

**Training loss (total)**

![Training Loss Total](figures/training_loss_total.png)

**Training loss (physics)**

![Training Loss Physics](figures/training_loss_physics.png)

**Legacy combined loss curve**

![Training Loss Curves](figures/training_loss_curves.png)

## Discussion

RK4 remains the most accurate and reliable method for this well-defined ODE setting. Neural ODE provides a strong data-driven approximation. Vanilla PINN is more sensitive to optimization/scaling issues and exhibits larger long-time errors.

PINN+ shows that relatively simple design choices (domain rescaling, hard initial-condition enforcement, and Adam-to-L-BFGS training) can significantly improve both convergence and final prediction quality.

## Reproducibility

### Project Structure

```text
final_project/
├── requirements.txt
├── README.md
├── src/
│   ├── data.py
│   ├── rk4_solver.py
│   ├── neural_ode.py
│   ├── pinn.py
│   └── utils.py
└── experiments/
    └── compare_all.py
```

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
python experiments/compare_all.py
```
