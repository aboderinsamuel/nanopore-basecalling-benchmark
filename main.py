"""
Main script for running basecalling experiments and benchmarks.
Demonstrates the complete pipeline: data generation, training, and analysis.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.lstm_basecaller import LSTMBasecaller, LSTMTrainer
from models.tcn_basecaller import TCNBasecaller, TCNTrainer
from preprocessing.signal_processing import SignalProcessor
from decoding.ctc_decoder import CTCDecoder, QualityFilter
from benchmarking.analyzer import BasecallerBenchmark
from utils.data_generator import generate_dataset
from utils.metrics import calculate_accuracy_metrics


class NanoporeDataset(Dataset):
    """PyTorch Dataset for nanopore signals."""
    
    def __init__(self, signals, labels, processor=None):
        self.signals = signals
        self.labels = labels
        self.processor = processor or SignalProcessor()
    
    def __len__(self):
        return len(self.signals)
    
    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        
        # Preprocess signal
        signal = self.processor.preprocess(signal)
        
        return signal, label


def collate_fn(batch):
    """Custom collate function for variable-length sequences."""
    signals, labels = zip(*batch)
    
    # Find max lengths
    max_signal_len = max(len(s) for s in signals)
    
    # Pad signals
    padded_signals = []
    signal_lengths = []
    
    for signal in signals:
        signal_len = len(signal)
        signal_lengths.append(signal_len)
        
        # Pad
        padded = np.pad(signal, (0, max_signal_len - signal_len), 
                       mode='constant', constant_values=0)
        padded_signals.append(padded)
    
    # Stack
    signals_tensor = torch.FloatTensor(padded_signals).unsqueeze(2)  # (batch, seq, 1)
    
    # Concatenate labels
    labels_list = [torch.LongTensor(label) for label in labels]
    labels_tensor = torch.cat(labels_list)
    
    # Label lengths
    label_lengths = torch.LongTensor([len(label) for label in labels])
    signal_lengths = torch.LongTensor(signal_lengths)
    
    return signals_tensor, labels_tensor, signal_lengths, label_lengths


def train_model(model_type='lstm', num_epochs=30, batch_size=16):
    """
    Train a basecalling model.
    
    Args:
        model_type: 'lstm' or 'tcn'
        num_epochs: Number of training epochs
        batch_size: Batch size
        
    Returns:
        Trained model and training history
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Basecaller")
    print(f"{'='*60}\n")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Generate dataset
    print("Generating training data...")
    train_data = generate_dataset(num_samples=800, seq_length=100)
    val_data = generate_dataset(num_samples=200, seq_length=100)
    
    # Create datasets
    processor = SignalProcessor(normalization='zscore', apply_median_filter=True)
    train_dataset = NanoporeDataset(train_data['signals'], train_data['labels'], processor)
    val_dataset = NanoporeDataset(val_data['signals'], val_data['labels'], processor)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, collate_fn=collate_fn)
    
    # Create model
    if model_type == 'lstm':
        model = LSTMBasecaller(
            input_size=1,
            hidden_size=256,
            num_layers=3,
            num_classes=5,
            dropout=0.3,
            bidirectional=True
        )
        trainer = LSTMTrainer(model, learning_rate=0.001, device=device)
    else:  # tcn
        model = TCNBasecaller(
            input_size=1,
            num_channels=[64, 128, 256],
            kernel_size=3,
            dropout=0.2,
            num_classes=5
        )
        trainer = TCNTrainer(model, learning_rate=0.001, device=device)
    
    # Train
    history = trainer.train(train_loader, val_loader, num_epochs=num_epochs,
                          early_stopping_patience=10)
    
    print(f"\n{model_type.upper()} Training Complete!")
    print(f"Best Validation Loss: {history['best_val_loss']:.4f}\n")
    
    return model, history, val_data


def benchmark_models():
    """Run comprehensive benchmarking of both models."""
    print(f"\n{'='*60}")
    print("COMPREHENSIVE MODEL BENCHMARKING")
    print(f"{'='*60}\n")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Generate test data
    print("Generating test data...")
    test_data = generate_dataset(num_samples=200, seq_length=100)
    
    processor = SignalProcessor(normalization='zscore', apply_median_filter=True)
    test_dataset = NanoporeDataset(test_data['signals'], test_data['labels'], processor)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)
    
    # Load or train models
    decoder = CTCDecoder(blank_idx=4, beam_width=5)
    
    models_dict = {}
    
    # LSTM
    if os.path.exists('best_lstm_model.pth'):
        print("Loading LSTM model...")
        lstm_model = LSTMBasecaller(input_size=1, hidden_size=256, num_layers=3, 
                                   num_classes=5, dropout=0.3, bidirectional=True)
        lstm_model.load_state_dict(torch.load('best_lstm_model.pth'))
        models_dict['LSTM'] = (lstm_model, decoder)
    else:
        print("Training LSTM model...")
        lstm_model, lstm_history, _ = train_model('lstm', num_epochs=20, batch_size=16)
        models_dict['LSTM'] = (lstm_model, decoder)
    
    # TCN
    if os.path.exists('best_tcn_model.pth'):
        print("Loading TCN model...")
        tcn_model = TCNBasecaller(input_size=1, num_channels=[64, 128, 256],
                                 kernel_size=3, dropout=0.2, num_classes=5)
        tcn_model.load_state_dict(torch.load('best_tcn_model.pth'))
        models_dict['TCN'] = (tcn_model, decoder)
    else:
        print("Training TCN model...")
        tcn_model, tcn_history, _ = train_model('tcn', num_epochs=20, batch_size=16)
        models_dict['TCN'] = (tcn_model, decoder)
    
    # Benchmark
    benchmark = BasecallerBenchmark(list(models_dict.values())[0][0], decoder, device)
    
    # Compare models
    comparison_df = benchmark.accuracy_speed_tradeoff(
        models_dict, test_loader, test_data['sequences']
    )
    
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    print(comparison_df.to_string(index=False))
    print()
    
    # Generate plots
    benchmark.plot_accuracy_speed_tradeoff(comparison_df, 'results_tradeoff.png')
    
    # Generate report
    benchmark.generate_report('benchmark_report.txt')
    
    return comparison_df


def demo_inference():
    """Demo: Generate a sequence and basecall it."""
    print(f"\n{'='*60}")
    print("BASECALLING DEMO")
    print(f"{'='*60}\n")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Generate a single test sequence
    from utils.data_generator import NanoporeDataGenerator
    generator = NanoporeDataGenerator()
    
    test_seq = generator.generate_sequence(50)
    signal, labels = generator.sequence_to_signal(test_seq)
    
    print(f"Reference Sequence: {test_seq}\n")
    
    # Preprocess
    processor = SignalProcessor(normalization='zscore', apply_median_filter=True)
    processed_signal = processor.preprocess(signal)
    
    # Prepare input
    signal_tensor = torch.FloatTensor(processed_signal).unsqueeze(0).unsqueeze(2)
    signal_tensor = signal_tensor.to(device)
    
    # Load model and decode
    decoder = CTCDecoder(blank_idx=4, beam_width=5)
    
    for model_name, model_path in [('LSTM', 'best_lstm_model.pth'), 
                                   ('TCN', 'best_tcn_model.pth')]:
        if os.path.exists(model_path):
            if model_name == 'LSTM':
                model = LSTMBasecaller(input_size=1, hidden_size=256, num_layers=3,
                                     num_classes=5, dropout=0.3, bidirectional=True)
            else:
                model = TCNBasecaller(input_size=1, num_channels=[64, 128, 256],
                                    kernel_size=3, dropout=0.2, num_classes=5)
            
            model.load_state_dict(torch.load(model_path))
            model = model.to(device)
            model.eval()
            
            with torch.no_grad():
                log_probs = model(signal_tensor)
                decoded = decoder.greedy_decode(log_probs)
            
            # Calculate accuracy
            from utils.metrics import edit_distance, sequence_identity
            ed = edit_distance(test_seq, decoded[0])
            identity = sequence_identity(test_seq, decoded[0])
            
            print(f"{model_name} Prediction: {decoded[0]}")
            print(f"  Edit Distance: {ed}")
            print(f"  Identity: {identity:.2f}%\n")
        else:
            print(f"{model_name} model not found. Train it first.\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Basecalling Algorithm Performance Analyzer')
    parser.add_argument('--mode', type=str, default='full', 
                       choices=['train', 'benchmark', 'demo', 'full'],
                       help='Operation mode')
    parser.add_argument('--model', type=str, default='lstm',
                       choices=['lstm', 'tcn', 'both'],
                       help='Model type to train')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for training')
    
    args = parser.parse_args()
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    if args.mode == 'train':
        if args.model == 'both':
            train_model('lstm', args.epochs, args.batch_size)
            train_model('tcn', args.epochs, args.batch_size)
        else:
            train_model(args.model, args.epochs, args.batch_size)
            
    elif args.mode == 'benchmark':
        benchmark_models()
        
    elif args.mode == 'demo':
        demo_inference()
        
    else:  # full
        # Train both models
        print("Running full pipeline...\n")
        lstm_model, lstm_history, lstm_val_data = train_model('lstm', args.epochs, args.batch_size)
        tcn_model, tcn_history, tcn_val_data = train_model('tcn', args.epochs, args.batch_size)
        
        # Plot convergence
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        decoder = CTCDecoder(blank_idx=4, beam_width=5)
        
        benchmark = BasecallerBenchmark(lstm_model, decoder, device)
        benchmark.plot_convergence(lstm_history, 'results/lstm_convergence.png')
        
        benchmark = BasecallerBenchmark(tcn_model, decoder, device)
        benchmark.plot_convergence(tcn_history, 'results/tcn_convergence.png')
        
        # Run comprehensive benchmarks
        print("\n" + "="*60)
        benchmark_models()
        
        # Run demo
        demo_inference()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)
        print("\nGenerated files:")
        print("  - best_lstm_model.pth (trained LSTM model)")
        print("  - best_tcn_model.pth (trained TCN model)")
        print("  - results/lstm_convergence.png")
        print("  - results/tcn_convergence.png")
        print("  - results_tradeoff.png")
        print("  - benchmark_report.txt")
        print()


if __name__ == '__main__':
    main()
