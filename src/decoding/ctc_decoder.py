"""
CTC (Connectionist Temporal Classification) decoding utilities.
Implements greedy decoding and beam search for basecalling.
"""

import torch
import numpy as np
from collections import defaultdict
import heapq


class CTCDecoder:
    """
    Decoder for CTC outputs from basecalling models.
    """
    
    def __init__(self, blank_idx=4, beam_width=5):
        """
        Args:
            blank_idx: Index of the blank token in CTC
            beam_width: Width for beam search decoding
        """
        self.blank_idx = blank_idx
        self.beam_width = beam_width
        
        # DNA base mapping
        self.idx_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: '-'}
        self.base_to_idx = {v: k for k, v in self.idx_to_base.items()}
    
    def greedy_decode(self, log_probs):
        """
        Greedy CTC decoding - select most probable token at each timestep.
        
        Args:
            log_probs: Log probabilities from model (batch, seq_len, num_classes)
            
        Returns:
            List of decoded sequences
        """
        # Get most probable class at each timestep
        predictions = torch.argmax(log_probs, dim=2)  # (batch, seq_len)
        
        decoded_sequences = []
        
        for pred in predictions:
            # Convert to list
            pred_list = pred.cpu().numpy().tolist()
            
            # Collapse repeats and remove blanks
            decoded = []
            prev_token = None
            
            for token in pred_list:
                if token != self.blank_idx and token != prev_token:
                    decoded.append(token)
                prev_token = token
            
            # Convert to DNA sequence
            sequence = ''.join([self.idx_to_base[idx] for idx in decoded])
            decoded_sequences.append(sequence)
        
        return decoded_sequences
    
    def beam_search_decode(self, log_probs, return_scores=False):
        """
        Beam search CTC decoding for better accuracy.
        
        Args:
            log_probs: Log probabilities (batch, seq_len, num_classes)
            return_scores: Whether to return beam scores
            
        Returns:
            List of decoded sequences (and optionally scores)
        """
        batch_size = log_probs.size(0)
        decoded_sequences = []
        scores_list = []
        
        for b in range(batch_size):
            probs = log_probs[b].cpu().numpy()  # (seq_len, num_classes)
            
            # Initialize beam with empty sequence
            beams = [([], 0.0)]  # (sequence, score)
            
            for t in range(probs.shape[0]):
                new_beams = defaultdict(lambda: float('-inf'))
                
                for seq, score in beams:
                    # Get last token
                    last_token = seq[-1] if seq else None
                    
                    # Try all possible tokens
                    for token in range(probs.shape[1]):
                        token_score = probs[t, token]
                        
                        if token == self.blank_idx:
                            # Blank: extend current sequence
                            new_seq = tuple(seq)
                            new_beams[new_seq] = max(new_beams[new_seq], 
                                                     score + token_score)
                        else:
                            if token == last_token:
                                # Same as last token: extend without repeat
                                new_seq = tuple(seq)
                                new_beams[new_seq] = max(new_beams[new_seq], 
                                                         score + token_score)
                            else:
                                # Different token: add to sequence
                                new_seq = tuple(seq + [token])
                                new_beams[new_seq] = max(new_beams[new_seq], 
                                                         score + token_score)
                
                # Keep top beams
                beams = heapq.nlargest(self.beam_width, new_beams.items(), 
                                      key=lambda x: x[1])
            
            # Get best beam
            best_seq, best_score = beams[0]
            
            # Convert to DNA sequence
            sequence = ''.join([self.idx_to_base[idx] for idx in best_seq])
            decoded_sequences.append(sequence)
            
            if return_scores:
                scores_list.append(best_score)
        
        if return_scores:
            return decoded_sequences, scores_list
        return decoded_sequences
    
    def decode_with_quality(self, log_probs, min_quality=0.8):
        """
        Decode with quality filtering based on confidence scores.
        
        Args:
            log_probs: Log probabilities
            min_quality: Minimum quality threshold (0-1)
            
        Returns:
            Decoded sequences and quality flags
        """
        sequences = self.greedy_decode(log_probs)
        qualities = []
        
        for b in range(log_probs.size(0)):
            probs = torch.exp(log_probs[b])  # Convert to probabilities
            max_probs = torch.max(probs, dim=1)[0]
            avg_confidence = torch.mean(max_probs).item()
            
            qualities.append(avg_confidence >= min_quality)
        
        return sequences, qualities
    
    def calculate_sequence_confidence(self, log_probs, decoded_sequence):
        """
        Calculate confidence score for a decoded sequence.
        
        Args:
            log_probs: Log probabilities (seq_len, num_classes)
            decoded_sequence: Decoded sequence string
            
        Returns:
            Confidence score (0-1)
        """
        probs = torch.exp(log_probs)
        max_probs = torch.max(probs, dim=1)[0]
        return torch.mean(max_probs).item()


class QualityFilter:
    """
    Post-processing quality filter for basecalled sequences.
    """
    
    def __init__(self, min_length=10, max_length=10000, 
                 min_confidence=0.7, min_quality_score=0.8):
        """
        Args:
            min_length: Minimum sequence length
            max_length: Maximum sequence length
            min_confidence: Minimum average confidence
            min_quality_score: Minimum quality score
        """
        self.min_length = min_length
        self.max_length = max_length
        self.min_confidence = min_confidence
        self.min_quality_score = min_quality_score
    
    def filter_sequences(self, sequences, confidences=None, quality_scores=None):
        """
        Filter sequences based on quality metrics.
        
        Args:
            sequences: List of DNA sequences
            confidences: List of confidence scores (optional)
            quality_scores: List of quality scores (optional)
            
        Returns:
            Filtered sequences and their indices
        """
        filtered = []
        indices = []
        
        for i, seq in enumerate(sequences):
            # Length check
            if len(seq) < self.min_length or len(seq) > self.max_length:
                continue
            
            # Confidence check
            if confidences is not None:
                if confidences[i] < self.min_confidence:
                    continue
            
            # Quality score check
            if quality_scores is not None:
                if quality_scores[i] < self.min_quality_score:
                    continue
            
            # Check for valid bases only
            if all(base in 'ACGT' for base in seq):
                filtered.append(seq)
                indices.append(i)
        
        return filtered, indices
    
    def calculate_gc_content(self, sequence):
        """Calculate GC content percentage."""
        if len(sequence) == 0:
            return 0.0
        gc_count = sum(1 for base in sequence if base in 'GC')
        return (gc_count / len(sequence)) * 100
    
    def filter_by_gc_content(self, sequences, min_gc=30, max_gc=70):
        """
        Filter sequences by GC content.
        
        Args:
            sequences: List of sequences
            min_gc: Minimum GC percentage
            max_gc: Maximum GC percentage
            
        Returns:
            Filtered sequences
        """
        filtered = []
        
        for seq in sequences:
            gc = self.calculate_gc_content(seq)
            if min_gc <= gc <= max_gc:
                filtered.append(seq)
        
        return filtered


def ctc_decode_batch(model, signals, decoder, method='greedy'):
    """
    Decode a batch of signals using CTC.
    
    Args:
        model: Trained basecaller model
        signals: Batch of preprocessed signals
        decoder: CTCDecoder instance
        method: 'greedy' or 'beam_search'
        
    Returns:
        Decoded sequences
    """
    model.eval()
    
    with torch.no_grad():
        log_probs = model(signals)
        
        if method == 'greedy':
            sequences = decoder.greedy_decode(log_probs)
        elif method == 'beam_search':
            sequences = decoder.beam_search_decode(log_probs)
        else:
            raise ValueError(f"Unknown decoding method: {method}")
    
    return sequences
