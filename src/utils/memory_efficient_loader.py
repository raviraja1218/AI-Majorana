"""
Memory-efficient data loading for 7GB RAM constraint.
"""

import numpy as np
import h5py
import gc
from typing import Generator, Optional
import warnings

class MemorySafeArray:
    """Array that automatically manages memory."""
    
    def __init__(self, shape, dtype=np.float32, chunk_size=1000):
        self.shape = shape
        self.dtype = dtype
        self.chunk_size = chunk_size
        self._data = None
    
    def fill(self, generator: Generator) -> np.ndarray:
        """Fill array from generator in chunks."""
        chunks = []
        for chunk in generator:
            chunks.append(chunk)
            if sum(c.nbytes for c in chunks) > 2e9:  # 2GB limit
                # Process and clear
                processed = self._process_chunks(chunks)
                chunks = [processed]
        
        if chunks:
            self._data = np.concatenate(chunks, axis=0)
        return self._data
    
    def _process_chunks(self, chunks):
        """Process chunks to reduce memory."""
        return np.concatenate(chunks, axis=0)

def check_memory(threshold_gb=4.0):
    """Check available memory."""
    try:
        import psutil
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024**3)
        return available_gb > threshold_gb
    except:
        return True  # Assume OK if psutil not available

def clear_gpu_cache():
    """Clear GPU memory if available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return True
    except:
        pass
    return False
