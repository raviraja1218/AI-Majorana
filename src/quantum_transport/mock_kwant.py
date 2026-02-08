#!/usr/bin/env python3
"""
Mock Kwant implementation for Phase 3 development
Use this while fixing Kwant installation
"""

import numpy as np
from typing import List, Tuple, Dict, Any
import warnings

class MockLattice:
    """Mock lattice class"""
    def __init__(self, name="chain"):
        self.name = name
    
    def __call__(self, pos):
        return MockSite(pos)

class MockSite:
    """Mock site class"""
    def __init__(self, pos):
        self.pos = pos
        self.tag = tuple(pos) if hasattr(pos, '__len__') else (pos,)

class MockBuilder:
    """Mock builder class"""
    def __init__(self):
        self.sites = {}
        self.hoppings = {}
    
    def __setitem__(self, key, value):
        if isinstance(key, MockSite):
            self.sites[key] = value
        elif isinstance(key, tuple) and len(key) == 2:
            self.hoppings[key] = value
    
    def finalized(self):
        return MockSystem(self)

class MockSystem:
    """Mock finalized system"""
    def __init__(self, builder):
        self.builder = builder
        self.graph = MockGraph(len(builder.sites))
        
        # Create Hamiltonian matrix
        n_sites = len(builder.sites)
        self.H = np.zeros((n_sites, n_sites), dtype=complex)
        
        # Add onsite terms
        sites_list = list(builder.sites.keys())
        for i, (site, value) in enumerate(builder.sites.items()):
            self.H[i, i] = value if np.isscalar(value) else np.mean(value)
        
        # Add hopping terms
        for (site1, site2), value in builder.hoppings.items():
            i = sites_list.index(site1)
            j = sites_list.index(site2)
            self.H[i, j] = value if np.isscalar(value) else np.mean(value)
            self.H[j, i] = np.conj(self.H[i, j])  # Hermitian

class MockGraph:
    """Mock graph class"""
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.num_edges = 0

def lattice_chain():
    """Mock chain lattice"""
    return MockLattice("chain")

def lattice_square():
    """Mock square lattice"""
    return MockLattice("square")

# Mock version info
__version__ = "1.5.0.mock"

# Create mock module
import sys
class MockModule:
    """Mock module to replace kwant"""
    def __init__(self):
        self.lattice = type('lattice', (), {
            'chain': lattice_chain,
            'square': lattice_square
        })()
        self.Builder = MockBuilder
        self.__version__ = __version__
    
    def __getattr__(self, name):
        if name in ['lattice_chain', 'chain']:
            return lattice_chain
        elif name in ['lattice_square', 'square']:
            return lattice_square
        elif name == '__version__':
            return __version__
        else:
            # Return a function that does nothing
            def mock_function(*args, **kwargs):
                warnings.warn(f"Mock function {name} called - real Kwant not installed")
                return None
            return mock_function

# Check if real kwant is installed
try:
    import kwant as real_kwant
    print("✅ Real Kwant found, using real implementation")
    sys.modules[__name__] = real_kwant
except ImportError:
    print("⚠️  Real Kwant not found, using mock implementation")
    print("   Install with: conda install -c conda-forge kwant")
    kwant = MockModule()
    sys.modules[__name__] = kwant
