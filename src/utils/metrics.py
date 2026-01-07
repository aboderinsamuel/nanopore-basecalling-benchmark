"""
Evaluation metrics for basecalling performance.
Includes edit distance, accuracy, and quality metrics.
"""

import numpy as np
from Bio import pairwise2
from Bio.Seq import Seq


def edit_distance(seq1, seq2):
    """
    Calculate Levenshtein edit distance between two sequences.
    
    Args:
        seq1: First sequence (reference)
        seq2: Second sequence (predicted)
        
    Returns:
        Edit distance (number of edits needed)
    """
    len1, len2 = len(seq1), len(seq2)
    
    # Create DP table
    dp = np.zeros((len1 + 1, len2 + 1), dtype=int)
    
    # Initialize
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    
    # Fill DP table
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j],    # deletion
                                   dp[i][j-1],    # insertion
                                   dp[i-1][j-1])  # substitution
    
    return dp[len1][len2]


def sequence_identity(ref_seq, pred_seq):
    """
    Calculate sequence identity percentage.
    
    Args:
        ref_seq: Reference sequence
        pred_seq: Predicted sequence
        
    Returns:
        Identity percentage (0-100)
    """
    if len(ref_seq) == 0:
        return 0.0
    
    # Use global alignment
    alignments = pairwise2.align.globalxx(ref_seq, pred_seq, one_alignment_only=True)
    
    if not alignments:
        return 0.0
    
    alignment = alignments[0]
    aligned_ref = alignment.seqA
    aligned_pred = alignment.seqB
    
    # Count matches
    matches = sum(1 for a, b in zip(aligned_ref, aligned_pred) if a == b and a != '-')
    identity = (matches / len(ref_seq)) * 100
    
    return identity


def calculate_accuracy_metrics(ref_sequences, pred_sequences):
    """
    Calculate comprehensive accuracy metrics.
    
    Args:
        ref_sequences: List of reference sequences
        pred_sequences: List of predicted sequences
        
    Returns:
        Dictionary of metrics
    """
    assert len(ref_sequences) == len(pred_sequences), "Sequence lists must have same length"
    
    edit_distances = []
    identities = []
    length_ratios = []
    
    for ref, pred in zip(ref_sequences, pred_sequences):
        # Edit distance
        ed = edit_distance(ref, pred)
        edit_distances.append(ed)
        
        # Sequence identity
        identity = sequence_identity(ref, pred)
        identities.append(identity)
        
        # Length ratio
        if len(ref) > 0:
            length_ratio = len(pred) / len(ref)
            length_ratios.append(length_ratio)
    
    metrics = {
        'mean_edit_distance': np.mean(edit_distances),
        'median_edit_distance': np.median(edit_distances),
        'mean_identity': np.mean(identities),
        'median_identity': np.median(identities),
        'min_identity': np.min(identities),
        'max_identity': np.max(identities),
        'mean_length_ratio': np.mean(length_ratios),
        'perfect_matches': sum(1 for i in identities if i == 100.0),
        'total_sequences': len(ref_sequences)
    }
    
    return metrics


def quality_score(identity, length_ratio):
    """
    Calculate a combined quality score.
    
    Args:
        identity: Sequence identity percentage
        length_ratio: Ratio of predicted to reference length
        
    Returns:
        Quality score (0-100)
    """
    # Penalize length deviations
    length_penalty = abs(1.0 - length_ratio) * 20
    quality = max(0, identity - length_penalty)
    
    return quality


def filter_by_quality(sequences, identities, threshold=90.0):
    """
    Filter sequences by quality threshold.
    
    Args:
        sequences: List of predicted sequences
        identities: List of identity scores
        threshold: Minimum identity threshold
        
    Returns:
        Filtered sequences and their identities
    """
    filtered_seqs = []
    filtered_ids = []
    
    for seq, identity in zip(sequences, identities):
        if identity >= threshold:
            filtered_seqs.append(seq)
            filtered_ids.append(identity)
    
    return filtered_seqs, filtered_ids


def per_base_accuracy(ref_seq, pred_seq):
    """
    Calculate per-base accuracy (simple match percentage).
    
    Args:
        ref_seq: Reference sequence
        pred_seq: Predicted sequence
        
    Returns:
        Accuracy percentage
    """
    min_len = min(len(ref_seq), len(pred_seq))
    if min_len == 0:
        return 0.0
    
    matches = sum(1 for i in range(min_len) if ref_seq[i] == pred_seq[i])
    return (matches / min_len) * 100
