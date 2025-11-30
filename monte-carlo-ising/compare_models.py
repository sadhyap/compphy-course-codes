"""
Compare Multiple Ising Model Configurations
Run multiple simulations and plot them side-by-side for comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
from ising_model import IsingModel
import time


def run_single_simulation(N, J, lattice_type, T_range, therm_steps, measure_steps, label):
    """Run a single simulation and return results with label."""
    print(f"Running: {label}...")
    model = IsingModel(N=N, J=J, lattice_type=lattice_type)
    results = model.simulate(T_range, therm_steps, measure_steps)
    return results, label


def plot_comparison(all_results, save_name='comparison_results.png'):
    """
    Create comparison plots for multiple configurations.
    
    Args:
        all_results (list): List of (results, label) tuples
        save_name (str): Filename for saved plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Ising Model Comparison', fontsize=16, fontweight='bold', y=0.995)
    
    colors = ['royalblue', 'crimson', 'forestgreen', 'darkorange', 'purple', 'brown']
    
    for idx, (results, label) in enumerate(all_results):
        color = colors[idx % len(colors)]
        
        # Energy
        axes[0, 0].plot(results['T'], results['E'], 'o-', 
                        color=color, label=label, alpha=0.7, markersize=3)
        
        # Magnetization
        axes[0, 1].plot(results['T'], np.abs(results['M']), 'o-', 
                        color=color, label=label, alpha=0.7, markersize=3)
        
        # Specific Heat
        axes[1, 0].plot(results['T'], results['C'], 'o-', 
                        color=color, label=label, alpha=0.7, markersize=3)
        
        # Susceptibility
        axes[1, 1].plot(results['T'], results['X'], 'o-', 
                        color=color, label=label, alpha=0.7, markersize=3)
    
    # Configure Energy plot
    axes[0, 0].set_xlabel('Temperature (T)', fontsize=11)
    axes[0, 0].set_ylabel('Energy per site', fontsize=11)
    axes[0, 0].set_title('Energy vs Temperature', fontsize=12, fontweight='bold')
    axes[0, 0].grid(alpha=0.3, linestyle='--')
    axes[0, 0].legend(fontsize=9)
    
    # Configure Magnetization plot
    axes[0, 1].set_xlabel('Temperature (T)', fontsize=11)
    axes[0, 1].set_ylabel('|Magnetization| per site', fontsize=11)
    axes[0, 1].set_title('Magnetization vs Temperature', fontsize=12, fontweight='bold')
    axes[0, 1].grid(alpha=0.3, linestyle='--')
    axes[0, 1].legend(fontsize=9)
    
    # Configure Specific Heat plot
    axes[1, 0].set_xlabel('Temperature (T)', fontsize=11)
    axes[1, 0].set_ylabel('Specific Heat (Cv)', fontsize=11)
    axes[1, 0].set_title('Specific Heat vs Temperature', fontsize=12, fontweight='bold')
    axes[1, 0].grid(alpha=0.3, linestyle='--')
    axes[1, 0].legend(fontsize=9)
    
    # Configure Susceptibility plot
    axes[1, 1].set_xlabel('Temperature (T)', fontsize=11)
    axes[1, 1].set_ylabel('Susceptibility (χ)', fontsize=11)
    axes[1, 1].set_title('Susceptibility vs Temperature', fontsize=12, fontweight='bold')
    axes[1, 1].grid(alpha=0.3, linestyle='--')
    axes[1, 1].legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved as '{save_name}'")
    plt.show()


def main():
    """Main comparison routine."""
    print("=" * 60)
    print("ISING MODEL COMPARISON")
    print("=" * 60)
    print("Comparing different configurations:")
    print("  1. Ferromagnetic - Rectangular")
    print("  2. Antiferromagnetic - Rectangular")
    print("  3. Antiferromagnetic - Triangular")
    print("=" * 60)
    
    # Common parameters
    T_range = np.linspace(0.5, 7.1, 50)  # Fewer points for faster comparison
    therm_steps = 2000
    measure_steps = 10000
    
    # Configurations to compare
    configurations = [
        (10, 1.0, 'rectangular', 'Ferro (Rect)'),
        (10, -1.0, 'rectangular', 'Antiferro (Rect)'),
        (10, -1.0, 'triangular', 'Antiferro (Tri)'),
    ]
    
    all_results = []
    start_time = time.time()
    
    # Run all simulations
    for N, J, lattice, label in configurations:
        results, label = run_single_simulation(
            N, J, lattice, T_range, therm_steps, measure_steps, label
        )
        all_results.append((results, label))
    
    elapsed_time = time.time() - start_time
    
    print(f"\n✓ All simulations complete!")
    print(f"Total elapsed time: {elapsed_time:.2f} seconds")
    
    # Plot comparison
    print("\nGenerating comparison plots...")
    plot_comparison(all_results, 'comparison_results.png')
    
    # Print comparison summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    for results, label in all_results:
        T_c = results['T'][np.argmax(results['C'])]
        max_C = np.max(results['C'])
        print(f"\n{label}:")
        print(f"  Estimated Tc:     {T_c:.3f}")
        print(f"  Max Cv:           {max_C:.4f}")
        print(f"  Ground state E:   {np.min(results['E']):.4f}")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("KEY OBSERVATIONS")
    print("=" * 60)
    print("1. Ferro and Antiferro (Rectangular) have similar Tc")
    print("   → Bipartite lattice allows sublattice transformation")
    print("\n2. Antiferro (Triangular) has lower Tc")
    print("   → Geometric frustration weakens ordering")
    print("\n3. Antiferro (Triangular) has broader Cv peak")
    print("   → Frustration leads to gradual transition")
    print("=" * 60)


if __name__ == '__main__':
    main()