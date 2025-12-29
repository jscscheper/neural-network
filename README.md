# Advanced Datamining Library

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557c)
![License](https://img.shields.io/badge/License-Educational-lightgrey)

This project is a custom Python library designed for building, training, and visualizing neural networks and other machine learning models from scratch. It provides a deeper understanding of the internal workings of algorithms like Perceptrons, Linear Regression, and Multi-Layer Perceptrons (MLPs).

## Project Structure

- **`src/`**: Contains the core library code.
  - `model.py`: Implementation of machine learning models, layers, activation functions, and loss functions.
  - `data.py`: Utilities for data generation (synthetic datasets) and visualization.
- **`notebooks/`**: Jupyter notebooks demonstrating the usage of the library.
  - `showcase.ipynb`: A comprehensive guide and showcase of the library's features.
- **`data/`**: access to datasets used in the notebooks (e.g., MNIST).
- **`docs/`**: Documentation and related files.
- **`legacy/`**: Old or deprecated code.

## Features

### Models & Layers
- **Perceptron**: Basic implementation for linear classification.
- **Linear Regression**: For predicting continuous numeric values.
- **Neural Networks**: Modular design using layers:
  - `InputLayer`: Entry point for data.
  - `DenseLayer`: Fully connected layer.
  - `ActivationLayer`: Applies activation functions.
  - `SoftmaxLayer`: Special activation layer for multi-class classification.
  - `LossLayer`: Final layer to compute loss/error.

### Activation Functions
A wide variety of activation functions are implemented:
- `sigmoid`, `tanh`, `relu`, `softplus`, `softsign`
- `binary`, `linear`, `sign`
- `softmax` (via `SoftmaxLayer`)

### Loss Functions
- `mean_squared_error` (MSE)
- `mean_absolute_error` (MAE)
- `categorical_crossentropy`
- `binary_crossentropy`
- `hinge`

### Data & Visualization
- **Generators**: Create synthetic datasets for testing:
  - `linear`: Linear data for regression/classification.
  - `concentric`: Non-linear concentric circles.
  - `fractal`: Complex multi-class fractal data.
  - `mnist_mini`: Helper to load a subset of MNIST.
- **Visualizers**:
  - `scatter`: Scatter plots with decision boundaries.
  - `curve`: Plot loss curves over epochs.
  - `confusion`: Plot confusion matrices.
  - `graph`: Plot activation functions.

## Installation

1. Clone the repository.
2. Ensure you have Python 3 installed.
3. Install the required dependencies:
   ```bash
   pip install numpy matplotlib scikit-learn
   ```

## Usage

To use the library, add the `src` directory to your Python path or run your scripts/notebooks from a location where `src` is accessible.

### Example: Simple Neural Network

```python
import sys
sys.path.append('src') # Adjust path as necessary
import model
import data

# 1. Generate Data
xs, ys = data.concentric(num=300, noise=0.1)

# 2. Define Network Architecture
# Input(2) -> Dense(8) -> Tanh -> Dense(1) -> Tanh -> Loss(MSE)
network = model.InputLayer(2) + \
          model.DenseLayer(8) + model.ActivationLayer(8, activation=model.tanh) + \
          model.DenseLayer(1) + model.ActivationLayer(1, activation=model.tanh) + \
          model.LossLayer(loss=model.mean_squared_error)

# 3. Train the Model
history = network.fit(xs, ys, alpha=0.05, epochs=300, batch_size=10)

# 4. Visualize Results
data.curve(history)
data.scatter(xs, ys, model=network)
```

## Notebooks

For detailed examples and a deep dive into the library's capabilities, check out **`notebooks/showcase.ipynb`**. It covers:
- Visualizing activation functions.
- Comparisons of optimization techniques (batch sizes, learning rates).
- Deep learning tasks like MNIST classification.
