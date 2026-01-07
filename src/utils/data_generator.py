"""
Data generation utilities for simulating nanopore sequencing signals.
Generates synthetic electrical current signals corresponding to DNA sequences.
"""

import numpy as np
from Bio.Seq import Seq
import random


class NanoporeDataGenerator:
    """
    Generates synthetic nanopore electrical signals from DNA sequences.
    Simulates the characteristic current levels for different k-mers.
    """
    
    def __init__(self, signal_length=1000, noise_level=0.1):
        """
        Args:
            signal_length: Length of the signal to generate
            noise_level: Standard deviation of Gaussian noise
        """
        self.signal_length = signal_length
        self.noise_level = noise_level
        
        # DNA alphabet
        self.bases = ['A', 'C', 'G', 'T']
        self.base_to_idx = {base: idx for idx, base in enumerate(self.bases)}
        self.idx_to_base = {idx: base for base, idx in self.base_to_idx.items()}
        
        # Simulate k-mer current levels (3-mer model)
        self.kmer_size = 3
        self._generate_kmer_model()
        
    def _generate_kmer_model(self):
        """Generate synthetic current levels for each possible k-mer."""
        # Create reproducible k-mer current model
        np.random.seed(42)
        kmers = [''.join(kmer) for kmer in self._generate_all_kmers(self.kmer_size)]
        
        # Assign current levels: roughly 60-140 pA range
        self.kmer_currents = {}
        base_current = 100.0
        
        for kmer in kmers:
            # Different bases contribute differently to current
            current = base_current
            for i, base in enumerate(kmer):
                if base == 'A': current += 10 * (i + 1)
                elif base == 'C': current -= 5 * (i + 1)
                elif base == 'G': current += 5 * (i + 1)
                elif base == 'T': current -= 10 * (i + 1)
            
            # Add some variation
            current += np.random.randn() * 3
            self.kmer_currents[kmer] = current
            
    def _generate_all_kmers(self, k):
        """Generate all possible k-mers."""
        if k == 1:
            return [[base] for base in self.bases]
        
        smaller_kmers = self._generate_all_kmers(k - 1)
        return [kmer + [base] for kmer in smaller_kmers for base in self.bases]
    
    def generate_sequence(self, length):
        """
        Generate a random DNA sequence.
        
        Args:
            length: Length of sequence
            
        Returns:
            DNA sequence string
        """
        return ''.join(random.choices(self.bases, k=length))
    
    def sequence_to_signal(self, sequence):
        """
        Convert DNA sequence to simulated nanopore signal.
        
        Args:
            sequence: DNA sequence string
            
        Returns:
            signal: Numpy array of electrical current values
            labels: Integer-encoded sequence
        """
        # Pad sequence for k-mer generation
        padded_seq = 'A' * (self.kmer_size - 1) + sequence + 'A' * (self.kmer_size - 1)
        
        # Generate signal from k-mers
        raw_signal = []
        for i in range(len(sequence)):
            kmer = padded_seq[i:i + self.kmer_size]
            current = self.kmer_currents.get(kmer, 100.0)
            
            # Each k-mer produces multiple signal points (dwelling time variation)
            dwell_time = np.random.randint(8, 15)
            raw_signal.extend([current] * dwell_time)
        
        # Add Gaussian noise
        signal = np.array(raw_signal) + np.random.randn(len(raw_signal)) * self.noise_level * 10
        
        # Add drift (slow baseline shift)
        drift = np.linspace(0, np.random.randn() * 5, len(signal))
        signal += drift
        
        # Convert sequence to labels
        labels = [self.base_to_idx[base] for base in sequence]
        
        return signal.astype(np.float32), np.array(labels, dtype=np.int64)
    
    def generate_batch(self, batch_size, seq_length=100):
        """
        Generate a batch of training data.
        
        Args:
            batch_size: Number of samples
            seq_length: Length of each sequence
            
        Returns:
            signals: List of signal arrays
            labels: List of label arrays
            sequences: List of DNA sequences (for reference)
        """
        signals = []
        labels = []
        sequences = []
        
        for _ in range(batch_size):
            seq = self.generate_sequence(seq_length)
            signal, label = self.sequence_to_signal(seq)
            
            signals.append(signal)
            labels.append(label)
            sequences.append(seq)
        
        return signals, labels, sequences
    
    def decode_labels(self, label_indices):
        """Convert label indices back to DNA sequence."""
        return ''.join([self.idx_to_base[idx] for idx in label_indices])


def generate_dataset(num_samples=1000, seq_length=100):
    """
    Generate a complete dataset for training/testing.
    
    Args:
        num_samples: Number of sequences to generate
        seq_length: Length of each sequence
        
    Returns:
        Dictionary containing signals, labels, and sequences
    """
    generator = NanoporeDataGenerator()
    
    all_signals = []
    all_labels = []
    all_sequences = []
    
    print(f"Generating {num_samples} synthetic nanopore signals...")
    
    for i in range(0, num_samples, 100):
        batch_size = min(100, num_samples - i)
        signals, labels, sequences = generator.generate_batch(batch_size, seq_length)
        
        all_signals.extend(signals)
        all_labels.extend(labels)
        all_sequences.extend(sequences)
        
        if (i + batch_size) % 500 == 0:
            print(f"  Generated {i + batch_size}/{num_samples} samples")
    
    return {
        'signals': all_signals,
        'labels': all_labels,
        'sequences': all_sequences,
        'generator': generator
    }
