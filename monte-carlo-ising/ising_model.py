"""
Ising Model Monte Carlo Simulation
Author: [Your Name]
Description: Monte Carlo simulation of the 2D Ising model with support for 
             ferromagnetic and antiferromagnetic interactions on various lattices.
"""

import numpy as np
import random


class IsingModel:
    """
    2D Ising Model with Metropolis Monte Carlo algorithm.
    
    Attributes:
        N (int): Lattice size (N x N)
        J (float): Coupling constant (J > 0: ferromagnetic, J < 0: antiferromagnetic)
        lattice_type (str): 'rectangular' or 'triangular'
        config (np.ndarray): Current spin configuration
    """
    
    def __init__(self, N, J=1.0, lattice_type='rectangular'):
        """
        Initialize the Ising model.
        
        Args:
            N (int): Lattice size
            J (float): Coupling constant (default: 1.0 for ferromagnetic)
            lattice_type (str): 'rectangular' or 'triangular'
        """
        self.N = N
        self.J = J
        self.lattice_type = lattice_type
        self.config = self._initialize_lattice()
    
    def _initialize_lattice(self):
        """Generate random initial spin configuration."""
        return np.random.choice([-1, 1], size=(self.N, self.N))
    
    def _get_neighbors(self, i, j):
        """
        Get sum of neighboring spins based on lattice type.
        Uses periodic boundary conditions.
        
        Args:
            i, j (int): Lattice coordinates
            
        Returns:
            int: Sum of nearest neighbor spins
        """
        N = self.N
        
        if self.lattice_type == 'rectangular':
            # 4 nearest neighbors
            return (self.config[(i-1) % N, j] + 
                    self.config[(i+1) % N, j] + 
                    self.config[i, (j-1) % N] + 
                    self.config[i, (j+1) % N])
        
        elif self.lattice_type == 'triangular':
            # 6 nearest neighbors
            return (self.config[(i-1) % N, j] + 
                    self.config[(i+1) % N, j] + 
                    self.config[i, (j-1) % N] + 
                    self.config[i, (j+1) % N] +
                    self.config[(i-1) % N, (j-1) % N] +
                    self.config[(i+1) % N, (j+1) % N])
        
        else:
            raise ValueError(f"Unknown lattice type: {self.lattice_type}")
    
    def metropolis_step(self, beta):
        """
        Perform one Monte Carlo sweep (N^2 flip attempts).
        
        Args:
            beta (float): Inverse temperature (1/kT)
        """
        N = self.N
        for _ in range(N * N):
            i = random.randrange(N)
            j = random.randrange(N)
            
            s = self.config[i, j]
            nn = self._get_neighbors(i, j)
            delta_E = 2 * self.J * s * nn
            
            # Metropolis acceptance criterion
            if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
                self.config[i, j] *= -1
    
    def thermalize(self, beta, n_steps):
        """
        Thermalize the system at given temperature.
        
        Args:
            beta (float): Inverse temperature
            n_steps (int): Number of thermalization steps
        """
        for _ in range(n_steps):
            self.metropolis_step(beta)
    
    def get_energy(self):
        """
        Calculate total energy of current configuration.
        
        Returns:
            float: Total energy (normalized by counting each bond once)
        """
        energy = 0
        N = self.N
        for i in range(N):
            for j in range(N):
                s = self.config[i, j]
                nn = self.config[(i+1) % N, j] + self.config[i, (j+1) % N]
                energy += -self.J * s * nn
        return energy
    
    def get_magnetization(self):
        """
        Calculate total magnetization.
        
        Returns:
            float: Total magnetization (sum of all spins)
        """
        return np.sum(self.config)
    
    def simulate(self, T_range, therm_steps=3000, measure_steps=20000):
        """
        Run simulation over temperature range and compute thermodynamic quantities.
        
        Args:
            T_range (np.ndarray): Array of temperatures to simulate
            therm_steps (int): Number of thermalization steps
            measure_steps (int): Number of measurement steps
            
        Returns:
            dict: Dictionary containing arrays of E, M, C, X vs temperature
        """
        n_temps = len(T_range)
        E = np.zeros(n_temps)
        M = np.zeros(n_temps)
        C = np.zeros(n_temps)
        X = np.zeros(n_temps)
        
        for t, temp in enumerate(T_range):
            # Reinitialize for each temperature
            self.config = self._initialize_lattice()
            beta = 1.0 / temp
            
            # Thermalization
            self.thermalize(beta, therm_steps)
            
            # Measurements
            E1 = E2 = M1 = M2 = 0
            for _ in range(measure_steps):
                self.metropolis_step(beta)
                
                energy = self.get_energy()
                mag = self.get_magnetization()
                
                E1 += energy
                E2 += energy**2
                M1 += mag
                M2 += mag**2
            
            # Normalize by number of measurements
            E1 /= measure_steps
            E2 /= measure_steps
            M1 /= measure_steps
            M2 /= measure_steps
            
            # Compute intensive quantities
            N_sites = self.N**2
            E[t] = E1 / N_sites
            M[t] = M1 / N_sites
            C[t] = (E2 - E1**2) * beta**2 / N_sites
            X[t] = (M2 - M1**2) * beta / N_sites
        
        return {'T': T_range, 'E': E, 'M': M, 'C': C, 'X': X}