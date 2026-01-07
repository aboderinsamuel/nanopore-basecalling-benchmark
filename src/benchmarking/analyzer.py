"""
Benchmarking and performance analysis tools for basecalling models.
Analyzes accuracy, speed, and convergence characteristics.
"""

import torch
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import calculate_accuracy_metrics, edit_distance


class BasecallerBenchmark:
    """
    Comprehensive benchmarking suite for basecalling models.
    """
    
    def __init__(self, model, decoder, device='cpu'):
        """
        Args:
            model: Trained basecaller model
            decoder: CTC decoder instance
            device: Device to run inference on
        """
        self.model = model.to(device)
        self.device = device
        self.decoder = decoder
        
        self.results = {}
        
    def benchmark_accuracy(self, dataloader, reference_sequences):
        """
        Benchmark model accuracy on test data.
        
        Args:
            dataloader: Test data loader
            reference_sequences: List of ground truth sequences
            
        Returns:
            Dictionary of accuracy metrics
        """
        print("Benchmarking accuracy...")
        
        self.model.eval()
        all_predictions = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Decoding"):
                signals = batch[0].to(self.device)
                
                # Get predictions
                log_probs = self.model(signals)
                
                # Decode
                decoded = self.decoder.greedy_decode(log_probs)
                all_predictions.extend(decoded)
        
        # Calculate metrics
        metrics = calculate_accuracy_metrics(reference_sequences, all_predictions)
        
        self.results['accuracy'] = metrics
        return metrics
    
    def benchmark_speed(self, dataloader, num_batches=50):
        """
        Benchmark inference speed.
        
        Args:
            dataloader: Data loader
            num_batches: Number of batches to test
            
        Returns:
            Speed metrics
        """
        print("Benchmarking speed...")
        
        self.model.eval()
        times = []
        total_bases = 0
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_batches:
                    break
                
                signals, labels = batch[0], batch[1]
                signals = signals.to(self.device)
                batch_size = signals.size(0)
                
                # Measure inference time
                start_time = time.time()
                
                log_probs = self.model(signals)
                decoded = self.decoder.greedy_decode(log_probs)
                
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                
                elapsed = time.time() - start_time
                times.append(elapsed)
                
                # Count bases
                for seq in decoded:
                    total_bases += len(seq)
        
        # Calculate metrics
        avg_time = np.mean(times)
        std_time = np.std(times)
        throughput = total_bases / sum(times)
        
        speed_metrics = {
            'avg_inference_time': avg_time,
            'std_inference_time': std_time,
            'throughput_bases_per_sec': throughput,
            'total_bases_processed': total_bases,
            'num_batches': len(times)
        }
        
        self.results['speed'] = speed_metrics
        return speed_metrics
    
    def analyze_convergence(self, training_history):
        """
        Analyze model convergence characteristics.
        
        Args:
            training_history: Dictionary with train/val losses
            
        Returns:
            Convergence metrics
        """
        print("Analyzing convergence...")
        
        train_losses = training_history['train_losses']
        val_losses = training_history['val_losses']
        
        # Find best epoch
        best_epoch = np.argmin(val_losses)
        best_val_loss = val_losses[best_epoch]
        
        # Calculate convergence speed (epochs to reach 90% of best)
        target_loss = best_val_loss / 0.9
        converged_at = None
        
        for i, loss in enumerate(val_losses):
            if loss <= target_loss:
                converged_at = i
                break
        
        # Calculate stability (variance in last 10 epochs)
        if len(val_losses) >= 10:
            stability = np.std(val_losses[-10:])
        else:
            stability = np.std(val_losses)
        
        convergence_metrics = {
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'final_train_loss': train_losses[-1],
            'converged_at_epoch': converged_at,
            'total_epochs': len(train_losses),
            'stability': stability,
            'overfitting_gap': train_losses[-1] - val_losses[-1]
        }
        
        self.results['convergence'] = convergence_metrics
        return convergence_metrics
    
    def accuracy_speed_tradeoff(self, models_dict, dataloader, reference_sequences):
        """
        Analyze accuracy vs speed tradeoff across multiple models.
        
        Args:
            models_dict: Dictionary of {name: (model, decoder)} pairs
            dataloader: Test data loader
            reference_sequences: Ground truth sequences
            
        Returns:
            Comparison dataframe
        """
        print("Analyzing accuracy-speed tradeoffs...")
        
        results = []
        
        for name, (model, decoder) in models_dict.items():
            print(f"\nEvaluating {name}...")
            
            # Create temporary benchmark
            bench = BasecallerBenchmark(model, decoder, self.device)
            
            # Measure accuracy
            acc_metrics = bench.benchmark_accuracy(dataloader, reference_sequences)
            
            # Measure speed
            speed_metrics = bench.benchmark_speed(dataloader, num_batches=20)
            
            # Combine results
            results.append({
                'Model': name,
                'Identity (%)': acc_metrics['mean_identity'],
                'Edit Distance': acc_metrics['mean_edit_distance'],
                'Throughput (bases/sec)': speed_metrics['throughput_bases_per_sec'],
                'Inference Time (ms)': speed_metrics['avg_inference_time'] * 1000,
                'Parameters': model.count_parameters()
            })
        
        df = pd.DataFrame(results)
        self.results['comparison'] = df
        
        return df
    
    def plot_convergence(self, training_history, save_path='convergence.png'):
        """
        Plot training convergence curves.
        
        Args:
            training_history: Training history dictionary
            save_path: Path to save plot
        """
        train_losses = training_history['train_losses']
        val_losses = training_history['val_losses']
        
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        
        plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Model Convergence', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Convergence plot saved to {save_path}")
    
    def plot_accuracy_speed_tradeoff(self, comparison_df, save_path='tradeoff.png'):
        """
        Plot accuracy vs speed tradeoff.
        
        Args:
            comparison_df: Comparison dataframe
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        for _, row in comparison_df.iterrows():
            plt.scatter(row['Throughput (bases/sec)'], row['Identity (%)'], 
                       s=200, alpha=0.6, label=row['Model'])
            plt.annotate(row['Model'], 
                        (row['Throughput (bases/sec)'], row['Identity (%)']),
                        xytext=(10, 5), textcoords='offset points',
                        fontsize=10, fontweight='bold')
        
        plt.xlabel('Throughput (bases/second)', fontsize=12)
        plt.ylabel('Sequence Identity (%)', fontsize=12)
        plt.title('Accuracy-Speed Tradeoff', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Tradeoff plot saved to {save_path}")
    
    def generate_report(self, output_path='benchmark_report.txt'):
        """
        Generate a comprehensive text report.
        
        Args:
            output_path: Path to save report
        """
        with open(output_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("BASECALLING PERFORMANCE BENCHMARK REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Accuracy metrics
            if 'accuracy' in self.results:
                f.write("ACCURACY METRICS\n")
                f.write("-" * 40 + "\n")
                for key, value in self.results['accuracy'].items():
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n")
            
            # Speed metrics
            if 'speed' in self.results:
                f.write("SPEED METRICS\n")
                f.write("-" * 40 + "\n")
                for key, value in self.results['speed'].items():
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n")
            
            # Convergence metrics
            if 'convergence' in self.results:
                f.write("CONVERGENCE METRICS\n")
                f.write("-" * 40 + "\n")
                for key, value in self.results['convergence'].items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
            
            # Comparison table
            if 'comparison' in self.results:
                f.write("MODEL COMPARISON\n")
                f.write("-" * 40 + "\n")
                f.write(self.results['comparison'].to_string())
                f.write("\n\n")
            
            f.write("=" * 60 + "\n")
        
        print(f"Report saved to {output_path}")
