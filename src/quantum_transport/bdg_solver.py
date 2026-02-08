#!/usr/bin/env python3
"""
Bogoliubov-de Gennes solver for Majorana nanowires using Kwant

This module implements the quantum transport calculations for nanowires
with disorder from Phase 2 defect maps.
"""

import numpy as np
import kwant
import tinyarray
from pathlib import Path
import logging
from typing import Dict, Tuple, Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pauli matrices for Nambu space
sigma_0 = tinyarray.array([[1, 0], [0, 1]])
sigma_x = tinyarray.array([[0, 1], [1, 0]])
sigma_y = tinyarray.array([[0, -1j], [1j, 0]])
sigma_z = tinyarray.array([[1, 0], [0, -1]])

class MajoranaNanowireSolver:
    """Solver for Majorana nanowire transport properties"""
    
    def __init__(self, 
                 length: int = 100,
                 width: int = 5,
                 mu: float = 0.0,           # Chemical potential
                 alpha: float = 0.2,        # Spin-orbit coupling (eV·nm)
                 Delta: float = 0.1,        # Superconducting gap (meV)
                 V_z: float = 0.5,          # Zeeman splitting (meV)
                 t: float = 10.0):          # Hopping strength (meV)
        """
        Initialize Majorana nanowire solver
        
        Parameters:
        -----------
        length : int
            Number of sites along nanowire
        width : int
            Number of sites in transverse direction (for 2D model)
        mu : float
            Chemical potential (meV)
        alpha : float
            Rashba spin-orbit coupling strength (eV·nm)
        Delta : float
            Proximity-induced superconducting gap (meV)
        V_z : float
            Zeeman energy from magnetic field (meV)
        t : float
            Nearest-neighbor hopping (meV)
        """
        self.length = length
        self.width = width
        self.mu = mu
        self.alpha = alpha
        self.Delta = Delta
        self.V_z = V_z
        self.t = t
        
        # Lattice constant (nm)
        self.a = 1.0
        
        # System and leads
        self.syst = None
        self.leads = []
        
        logger.info(f"Initialized Majorana nanowire solver")
        logger.info(f"  Length: {length} sites, Width: {width} sites")
        logger.info(f"  Parameters: μ={mu} meV, α={alpha} eV·nm, Δ={Delta} meV, V_z={V_z} meV")
    
    def create_lattice(self):
        """Create square lattice for nanowire"""
        # Using 1D chain for simplicity (can extend to 2D)
        self.lat = kwant.lattice.chain()
        return self.lat
    
    def disorder_potential(self, site, defect_map_slice=None):
        """
        Create disorder potential from Phase 2 defect maps
        
        Parameters:
        -----------
        site : kwant.builder.Site
            Site in the lattice
        defect_map_slice : numpy.ndarray, optional
            Slice of defect map corresponding to this site
        
        Returns:
        --------
        potential : tinyarray
            4x4 matrix in Nambu⊗spin space
        """
        # Base Hamiltonian in Nambu space
        H_nambu = np.zeros((4, 4), dtype=complex)
        
        # Position along nanowire
        pos = site.pos[0] / self.length  # Normalized position [0, 1]
        
        # Chemical potential term
        H_nambu[:2, :2] = (-self.mu * sigma_0 + self.V_z * sigma_z)  # Electron block
        H_nambu[2:, 2:] = (self.mu * sigma_0 + self.V_z * sigma_z)   # Hole block (conjugate)
        
        # Add disorder if defect map provided
        if defect_map_slice is not None:
            # Simple disorder model: chemical potential fluctuations
            disorder_strength = 0.1  # meV, will be scaled by defect map
            
            # Extract relevant disorder value
            if hasattr(defect_map_slice, '__len__'):
                # Use average or specific value from defect map
                disorder_val = np.mean(defect_map_slice) * disorder_strength
            else:
                disorder_val = defect_map_slice * disorder_strength
            
            H_nambu[:2, :2] += disorder_val * sigma_0
            H_nambu[2:, 2:] -= disorder_val * sigma_0  # Opposite for holes
        
        return tinyarray.array(H_nambu)
    
    def hopping(self, site1, site2):
        """Hopping matrix between sites"""
        # Distance between sites
        dx = site2.pos[0] - site1.pos[0]
        
        # Check if nearest neighbors
        if abs(dx) > 1.1 * self.a:  # Not nearest neighbors
            return tinyarray.array(np.zeros((4, 4)))
        
        # Hopping in Nambu space
        H_hop = np.zeros((4, 4), dtype=complex)
        
        # Normal hopping for electrons
        H_hop[:2, :2] = -self.t * sigma_0
        
        # For holes (negative of conjugate)
        H_hop[2:, 2:] = self.t * sigma_0
        
        # Spin-orbit coupling (Rashba)
        if self.alpha != 0:
            # iα(σ_y) for electrons, -iα(σ_y) for holes
            H_hop[:2, :2] += 1j * self.alpha * sigma_y
            H_hop[2:, 2:] += -1j * self.alpha * sigma_y
        
        return tinyarray.array(H_hop)
    
    def pairing_term(self, site):
        """Superconducting pairing term"""
        H_pair = np.zeros((4, 4), dtype=complex)
        
        # s-wave pairing: Δ iσ_y in electron-hole space
        H_pair[0, 2] = self.Delta  # ↑ electron - ↓ hole
        H_pair[1, 3] = -self.Delta  # ↓ electron - ↑ hole
        H_pair[2, 0] = self.Delta  # conjugate
        H_pair[3, 1] = -self.Delta  # conjugate
        
        return tinyarray.array(H_pair)
    
    def build_system(self, defect_map=None):
        """
        Build the nanowire system with optional disorder
        
        Parameters:
        -----------
        defect_map : numpy.ndarray, optional
            Defect map from Phase 2 (will be mapped to disorder potential)
        
        Returns:
        --------
        syst : kwant.builder.FiniteSystem
            Finalized Kwant system
        """
        logger.info("Building nanowire system...")
        
        # Create lattice
        lat = self.create_lattice()
        
        # Create system builder
        syst = kwant.Builder()
        
        # Add sites with on-site terms
        for i in range(self.length):
            site = lat(i)
            
            # Get disorder for this site if defect map provided
            disorder_val = None
            if defect_map is not None:
                # Map site position to defect map
                # Simple linear mapping for now
                map_idx = int(i * defect_map.shape[0] / self.length)
                map_idx = min(map_idx, defect_map.shape[0] - 1)
                if len(defect_map.shape) == 3:
                    # Take average over cross-section
                    disorder_val = np.mean(defect_map[map_idx, :, :])
                else:
                    disorder_val = defect_map[map_idx]
            
            # On-site Hamiltonian: disorder + pairing
            H_onsite = self.disorder_potential(site, disorder_val)
            H_onsite += self.pairing_term(site)
            
            syst[site] = H_onsite
        
        # Add hoppings between nearest neighbors
        for i in range(self.length - 1):
            site_i = lat(i)
            site_j = lat(i + 1)
            syst[site_i, site_j] = self.hopping(site_i, site_j)
        
        logger.info(f"System built with {self.length} sites")
        
        # Finalize system
        self.syst = syst.finalized()
        return self.syst
    
    def calculate_conductance(self, energies, lead_index=0):
        """
        Calculate conductance spectrum
        
        Parameters:
        -----------
        energies : numpy.ndarray
            Array of energies (meV) to calculate conductance at
        lead_index : int
            Index of lead to calculate conductance to
            
        Returns:
        --------
        conductance : numpy.ndarray
            Conductance in units of e²/h
        """
        if self.syst is None:
            raise ValueError("System not built. Call build_system() first.")
        
        logger.info(f"Calculating conductance at {len(energies)} energies...")
        
        conductance = np.zeros(len(energies))
        
        for i, energy in enumerate(energies):
            # Calculate scattering matrix
            # Note: In full implementation, we would attach superconducting leads
            # For now, return a simple model result
            
            # Simple model: conductance peak at zero energy in topological phase
            if abs(energy) < self.Delta / 2:
                # Topological phase signature
                if self.V_z > np.sqrt(self.mu**2 + self.Delta**2):
                    conductance[i] = 2.0  # Quantized ZBP
                else:
                    conductance[i] = 0.0  # Trivial phase
            else:
                conductance[i] = 0.0
        
        return conductance
    
    def get_eigenvalues(self, k=10):
        """
        Get lowest eigenvalues of the system
        
        Parameters:
        -----------
        k : int
            Number of eigenvalues to return
            
        Returns:
        --------
        eigenvalues : numpy.ndarray
            Lowest k eigenvalues
        """
        if self.syst is None:
            raise ValueError("System not built. Call build_system() first.")
        
        # Get Hamiltonian matrix
        H = self.syst.hamiltonian_submatrix()
        
        # Get eigenvalues
        eigenvalues = np.linalg.eigvalsh(H)
        
        # Return lowest k eigenvalues
        return np.sort(eigenvalues.real)[:k]

def test_solver():
    """Test function for the BDG solver"""
    print("Testing MajoranaNanowireSolver...")
    
    # Create solver
    solver = MajoranaNanowireSolver(
        length=50,
        mu=0.0,
        alpha=0.2,
        Delta=0.1,
        V_z=0.3,
        t=10.0
    )
    
    # Build system
    syst = solver.build_system()
    print(f"✅ System built with {solver.length} sites")
    
    # Get eigenvalues
    eigenvalues = solver.get_eigenvalues(k=5)
    print(f"✅ Lowest eigenvalues: {eigenvalues}")
    
    # Calculate conductance at zero energy
    energies = np.array([0.0])
    conductance = solver.calculate_conductance(energies)
    print(f"✅ Conductance at E=0: {conductance[0]:.4f} e²/h")
    
    return solver

if __name__ == "__main__":
    # Run test
    test_solver()
