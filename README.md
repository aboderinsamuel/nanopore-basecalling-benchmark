# Basecalling Algorithm Performance Analyzer

A comprehensive tool for implementing and benchmarking neural network architectures (LSTM, TCN) for DNA sequence basecalling from nanopore electrical signals.

## Features

- **Neural Network Architectures**
  - LSTM (Long Short-Term Memory) basecaller
  - TCN (Temporal Convolutional Network) basecaller
  
- **Signal Processing**
  - Raw nanopore current preprocessing
  - Normalization and filtering
  - Feature extraction

- **CTC Decoding**
  - Connectionist Temporal Classification
  - Beam search decoding
  - Quality filtering

- **Performance Analysis**
  - Accuracy metrics (edit distance, identity)
  - Speed benchmarking
  - Convergence analysis
  - Model comparison

## Project Structure

```
.
├── src/
│   ├── models/
│   │   ├── lstm_basecaller.py    # LSTM architecture
│   │   └── tcn_basecaller.py     # TCN architecture
│   ├── preprocessing/
│   │   └── signal_processing.py  # Signal preprocessing
│   ├── decoding/
│   │   └── ctc_decoder.py        # CTC decoding logic
│   ├── benchmarking/
│   │   └── analyzer.py           # Performance analysis
│   └── utils/
│       ├── data_generator.py     # Synthetic data generation
│       └── metrics.py            # Evaluation metrics
├── main.py                        # Main runner script
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run the full benchmarking pipeline
python main.py

# Train a specific model
python main.py --model lstm --epochs 50

# Benchmark only
python main.py --benchmark-only --model-path models/lstm_trained.pth
```

## Requirements

- Python 3.8+
- PyTorch
- BioPython
- NumPy
- Matplotlib

## Performance Metrics

- **Accuracy**: Edit distance, sequence identity
- **Speed**: Basecalls per second, inference time
- **Convergence**: Training loss, validation accuracy over epochs

## Citation

This implementation is designed for educational and research purposes in genomic sequence analysis.
