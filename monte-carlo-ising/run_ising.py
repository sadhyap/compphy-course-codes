"""
Unified Ising Model Simulation Script
Run simulations for ferromagnetic/antiferromagnetic on rectangular/triangular lattices.

Usage:
    python run_ising.py --interaction ferro --lattice rectangular
    python run_ising.py --interaction antiferro --lattice rectangular
    python run_ising.py --interaction antiferro --lattice triangular
"""

import numpy as np
import matplotlib.pyplot as plt
from ising_model import IsingModel
import time
import argparse


def plot_results(results, title, save_name):
    """
    Create publication-quality plots of simulation results.
    
    Args:
        results (dict): Dictionary with T, E, M, C, X arrays
        title (str): Main title for the plot
        save_name (str): Filename for saved plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    # Energy
    axes[0, 0].scatter(results['T'], results['E'], s=30, color='royalblue', 
                       alpha=0.7, edgecolors='navy', linewidth=0.5)
    axes[0, 0].set_xlabel('Temperature (T)', fontsize=12)
    axes[0, 0].set_ylabel('Energy per site', fontsize=12)
    axes[0, 0].set_title('Energy vs Temperature', fontsize=12, fontweight='bold')
    axes[0, 0].grid(alpha=0.3, linestyle='--')
    
    # Magnetization
    axes[0, 1].scatter(results['T'], np.abs(results['M']), s=30, color='crimson', 
                       alpha=0.7, edgecolors='darkred', linewidth=0.5)
    axes[0, 1].set_xlabel('Temperature (T)', fontsize=12)
    axes[0, 1].set_ylabel('|Magnetization| per site', fontsize=12)
    axes[0, 1].set_title('Magnetization vs Temperature', fontsize=12, fontweight='bold')
    axes[0, 1].grid(alpha=0.3, linestyle='--')
    
    # Specific Heat
    axes[1, 0].scatter(results['T'], results['C'], s=30, color='forestgreen', 
                       alpha=0.7, edgecolors='darkgreen', linewidth=0.5)
    axes[1, 0].set_xlabel('Temperature (T)', fontsize=12)
    axes[1, 0].set_ylabel('Specific Heat (Cv)', fontsize=12)
    axes[1, 0].set_title('Specific Heat vs Temperature', fontsize=12, fontweight='bold')
    axes[1, 0].grid(alpha=0.3, linestyle='--')
    
    # Susceptibility
    axes[1, 1].scatter(results['T'], results['X'], s=30, color='darkorange', 
                       alpha=0.7, edgecolors='orangered', linewidth=0.5)
    axes[1, 1].set_xlabel('Temperature (T)', fontsize=12)
    axes[1, 1].set_ylabel('Susceptibility (χ)', fontsize=12)
    axes[1, 1].set_title('Susceptibility vs Temperature', fontsize=12, fontweight='bold')
    axes[1, 1].grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"Plot saved as '{save_name}'")
    plt.show()


def find_critical_temperature(results):
    """
    Estimate critical temperature from peak in specific heat.
    
    Args:
        results (dict): Simulation results
        
    Returns:
        float: Estimated critical temperature
    """
    max_idx = np.argmax(results['C'])
    return results['T'][max_idx]


def print_summary(results, elapsed_time, interaction, lattice):
    """Print summary statistics."""
    T_c = find_critical_temperature(results)
    
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    print(f"Estimated Tc: {T_c:.3f}")
    
    if interaction == 'ferro' and lattice == 'rectangular':
        print(f"Exact Tc (Onsager): 2.269")
        print(f"Error: {abs(T_c - 2.269)/2.269 * 100:.2f}%")
    
    print(f"Max specific heat: {np.max(results['C']):.4f}")
    print(f"Max susceptibility: {np.max(results['X']):.4f}")
    print(f"Ground state energy: {np.min(results['E']):.4f}")
    print("=" * 60)


def print_physical_interpretation(interaction, lattice):
    """Print physical interpretation of results."""
    print("\n" + "=" * 60)
    print("PHYSICAL INTERPRETATION")
    print("=" * 60)
    
    if interaction == 'ferro':
        print("Below Tc: Spins are ordered (high |M|, low E)")
        print("At Tc:    Phase transition (peak in C and χ)")
        print("Above Tc: Spins are disordered (low |M|, high E)")
    else:  # antiferro
        if lattice == 'rectangular':
            print("Ground state: Checkerboard pattern (Néel order)")
            print("Below Tc:     Antiferromagnetic order maintained")
            print("At Tc:        Phase transition to paramagnetic state")
            print("Above Tc:     Thermally disordered spins")
            print("\nNote: On bipartite lattice, AF model maps to FM model")
            print("      via sublattice transformation → Tc same as FM")
        else:  # triangular
            print("⚠ GEOMETRIC FRUSTRATION PRESENT ⚠")
            print("Frustration: Cannot minimize all AF bonds on triangular lattice")
            print("Ground state: Highly degenerate (residual entropy)")
            print("Low T behavior: Different from square lattice AF")
            print("\nKey differences from rectangular lattice:")
            print("  • Non-bipartite lattice (frustration)")
            print("  • Lower Tc than rectangular lattice")
            print("  • Broader specific heat peak")
    
    print("=" * 60)


def main():
    """Main simulation routine."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Ising Model Monte Carlo Simulation')
    parser.add_argument('--interaction', type=str, default='ferro', 
                        choices=['ferro', 'antiferro'],
                        help='Interaction type: ferro or antiferro')
    parser.add_argument('--lattice', type=str, default='rectangular',
                        choices=['rectangular', 'triangular'],
                        help='Lattice type: rectangular or triangular')
    parser.add_argument('--N', type=int, default=None,
                        help='Lattice size (default: 10 for ferro, 16 for antiferro)')
    parser.add_argument('--nt', type=int, default=None,
                        help='Number of temperature points (default: 100 for ferro, 70 for antiferro)')
    parser.add_argument('--therm', type=int, default=3000,
                        help='Thermalization steps (default: 3000)')
    parser.add_argument('--measure', type=int, default=20000,
                        help='Measurement steps (default: 20000)')
    
    args = parser.parse_args()
    
    # Set defaults based on interaction type
    if args.N is None:
        args.N = 10 if args.interaction == 'ferro' else 16
    if args.nt is None:
        args.nt = 100 if args.interaction == 'ferro' else 70
    
    # Set coupling constant
    J = 1.0 if args.interaction == 'ferro' else -1.0
    
    # Set temperature range
    T_range = np.linspace(0.5, 7.1, args.nt)
    
    # Create descriptive names
    interaction_name = "Ferromagnetic" if args.interaction == 'ferro' else "Antiferromagnetic"
    lattice_name = args.lattice.capitalize()
    title = f"2D {interaction_name} Ising Model ({lattice_name})"
    filename = f"{args.interaction}_{args.lattice}"
    
    # Print simulation parameters
    print("=" * 60)
    print(f"2D {interaction_name.upper()} ISING MODEL")
    print(f"Lattice: {lattice_name}")
    print("=" * 60)
    print(f"Lattice size:          {args.N} x {args.N} ({args.N**2} spins)")
    
    if args.lattice == 'rectangular':
        print(f"Lattice geometry:      Rectangular (4 nearest neighbors)")
    else:
        print(f"Lattice geometry:      Triangular (6 nearest neighbors)")
    
    print(f"Coupling constant J:   {J:.1f} ({'ferromagnetic' if J > 0 else 'antiferromagnetic'})")
    print(f"Temperature range:     {T_range[0]:.2f} - {T_range[-1]:.2f}")
    print(f"Temperature points:    {args.nt}")
    print(f"Thermalization steps:  {args.therm}")
    print(f"Measurement steps:     {args.measure}")
    print(f"Total MC sweeps:       {args.nt * (args.therm + args.measure):,}")
    print("=" * 60)
    
    if args.interaction == 'ferro' and args.lattice == 'rectangular':
        print("\nExpected Tc (Onsager): 2.269")
    elif args.interaction == 'antiferro' and args.lattice == 'triangular':
        print("\n⚠ GEOMETRIC FRUSTRATION PRESENT ⚠")
        print("Triangular AF lattice: Cannot satisfy all bonds simultaneously")
    
    print("-" * 60)
    print("\nStarting simulation...")
    
    # Create model and run simulation
    start_time = time.time()
    model = IsingModel(N=args.N, J=J, lattice_type=args.lattice)
    results = model.simulate(T_range, args.therm, args.measure)
    elapsed_time = time.time() - start_time
    
    print("\n✓ Simulation complete!")
    
    # Print summary
    print_summary(results, elapsed_time, args.interaction, args.lattice)
    
    # Plot results
    print("\nGenerating plots...")
    plot_results(results, title, f"{filename}_results.png")
    
    # Save data
    output_file = f"{filename}_data.npz"
    np.savez(output_file, **results)
    print(f"\n✓ Data saved to '{output_file}'")
    
    # Print physical interpretation
    print_physical_interpretation(args.interaction, args.lattice)


if __name__ == '__main__':
    main()