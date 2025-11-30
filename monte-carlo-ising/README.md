# Monte Carlo Ising Model Simulations

Monte Carlo simulations of the 2D Ising model on various lattice geometries using the Metropolis algorithm.

## Overview

This project implements efficient Monte Carlo simulations to study phase transitions in the 2D Ising model with:
- **Ferromagnetic interactions** (J > 0) on rectangular lattices
- **Antiferromagnetic interactions** (J < 0) on rectangular and triangular lattices
- Computation of thermodynamic observables: energy, magnetization, specific heat, and susceptibility

## Features

- Object-oriented design with extensible lattice geometries
- Periodic boundary conditions
- Metropolis algorithm for efficient sampling
- Thermalization phase to reach equilibrium
- Statistical averaging over multiple configurations
- Publication-quality visualization

## Physics Background

The 2D Ising model is defined by the Hamiltonian:

```
H = -J Σ_{<i,j>} s_i s_j
```

where:
- `s_i ∈ {-1, +1}` are spin variables
- `J` is the coupling constant (J > 0: ferromagnetic, J < 0: antiferromagnetic)
- `Σ_{<i,j>}` denotes sum over nearest neighbors

The ferromagnetic model exhibits a phase transition at the critical temperature T_c ≈ 2.269 (in units where k_B = |J| = 1).

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/computational-physics-portfolio.git
cd computational-physics-portfolio/monte-carlo-ising

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Ferromagnetic Ising Model

```bash
python run_ferromagnetic.py
```

This simulates a 10×10 lattice with ferromagnetic coupling (J = 1.0) over temperatures T ∈ [0.5, 7.1].

### Antiferromagnetic Ising Model

```bash
python run_antiferromagnetic.py
```

This simulates a 16×16 lattice with antiferromagnetic coupling (J = -1.0).

### Triangular Lattice

```bash
python run_triangular.py
```

This simulates antiferromagnetic interactions on a triangular lattice (6 nearest neighbors).

## Code Structure

```
monte-carlo-ising/
├── ising_model.py              # Core IsingModel class
├── run_ferromagnetic.py        # Ferromagnetic simulation script
├── run_antiferromagnetic.py    # Antiferromagnetic simulation script
├── run_triangular.py           # Triangular lattice simulation
├── README.md                   # This file
└── requirements.txt            # Python dependencies
```

## Customization

You can easily modify simulation parameters in the run scripts:

```python
N = 20                              # Lattice size
J = 1.0                             # Coupling constant
T_range = np.linspace(0.5, 7.1, 100)  # Temperature range
therm_steps = 5000                  # Thermalization steps
measure_steps = 30000               # Measurement steps
```

## Results

The simulations produce:
- **Plots**: PNG files showing E(T), M(T), C(T), and χ(T)
- **Data**: NPZ files containing raw data for further analysis

Expected behavior:
- **Ferromagnetic**: Phase transition around T_c ≈ 2.269 with peak in specific heat and susceptibility
- **Antiferromagnetic**: Frustration effects, different critical behavior depending on lattice geometry

## Algorithm Details

1. **Initialization**: Random spin configuration
2. **Thermalization**: Run MC steps to reach thermal equilibrium
3. **Measurement**: Perform MC sweeps and accumulate statistics
4. **Metropolis step**: For each spin, accept flip with probability:
   - Accept if ΔE < 0 (energy decreases)
   - Accept with probability exp(-βΔE) if ΔE > 0

## Physical Units

- Temperature T in units of J/k_B
- Energy per site: E/N²
- Magnetization per site: M/N²
- All quantities are dimensionless with k_B = |J| = 1

## References

- Metropolis, N., et al. (1953). "Equation of State Calculations by Fast Computing Machines"
- Onsager, L. (1944). "Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition"

## Author

[Your Name] - Computational Physics Course Projects

## License

MIT License - Feel free to use this code for educational purposes.