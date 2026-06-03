# SNN Learning Lab

This repository is a staged learning project for spiking neural networks (SNNs). It starts with deep learning basics in PyTorch, then moves into single-neuron LIF dynamics and later SNN experiments.

## Project Structure

```txt
SNN/
  requirements.txt
  SNN学习路线.md
  SNN Learning Roadmap.md
  phase1/
    README_phase1.md
    phase1_mnist_data_check.py
    phase1_mnist_mlp.py
    phase1_mnist_mlp_plot.py
    phase1_cifar10_data_check.py
    phase1_cifar10_cnn.py
    phase1_cifar10_cnn_improved.py
  phase2/
    README_phase2.md
    phase2_single_lif.py
```

## Phases

- `phase1/`: PyTorch, MNIST, CIFAR-10, MLP/CNN training, loss and accuracy analysis, and basic overfitting mitigation.
- `phase2/`: Single LIF neuron experiments, including membrane potential accumulation, leakage, threshold firing, reset, refractory period, synaptic input, and excitatory/inhibitory effects.

## Environment

Recommended Python version: `Python 3.11`.

```powershell
conda create -n snn python=3.11 -y
conda activate snn
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The current `requirements.txt` targets an NVIDIA GPU environment with PyTorch CUDA 12.6 wheels. The scripts can still run on CPU, but training will be slower.

## Run Examples

From the project root:

```powershell
python .\phase1\phase1_mnist_data_check.py
python .\phase1\phase1_mnist_mlp.py
python .\phase1\phase1_cifar10_cnn_improved.py
python .\phase2\phase2_single_lif.py
```

## Data

Datasets are intentionally not committed. Scripts download or read datasets under `data/`, which is ignored by Git.

- MNIST is downloaded automatically by `torchvision`.
- CIFAR-10 can be downloaded automatically by `torchvision`, or manually placed at `data/cifar-10-python.tar.gz`.

## Notes

The detailed Chinese learning notes are in `SNN学习路线.md`, and the English translation is in `SNN Learning Roadmap.md`. Phase-specific explanations are available in each phase README.
