
# Neural Network from Scratch using NumPy

A simple feed-forward neural network built from scratch using Python and NumPy to classify handwritten digits (0–9) from the Scikit-learn Digits dataset.

The neural network's forward propagation, loss calculation, backpropagation, and gradient descent are implemented manually without using a deep learning framework.

## Features

- Implements a feed-forward neural network using NumPy.
- Uses ReLU activation in the hidden layer.
- Uses Softmax activation in the output layer.
- Implements cross-entropy loss.
- Implements backpropagation and mini-batch gradient descent.
- Tracks training loss and accuracy.
- Visualizes training performance and sample predictions.

## Network Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 64 | None |
| Hidden | 32 | ReLU |
| Output | 10 | Softmax |

## Dataset

This project uses the Scikit-learn Digits dataset.

- 1,797 handwritten digit images.
- Each image is 8 × 8 pixels.
- 64 input features per image.
- 10 output classes (digits 0–9).
- 80% training data and 20% testing data.

**Note:** This project uses the Scikit-learn Digits dataset, not the MNIST dataset.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Scikit-learn (for dataset loading only)

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/tanujadhav07/neural-network-from-scratch.git
   ```

2. Navigate to the project folder:

   ```bash
   cd neural-network-from-scratch
   ```

3. Install dependencies:

   ```bash
   python -m pip install numpy matplotlib scikit-learn
   ```

4. Run the program:

   ```bash
   python neural_network.py
   ```

## Output

The program generates:

- `training_curves.png` – Training loss and accuracy plots.
- `predictions.png` – Sample handwritten digit predictions.

## Learning Outcomes

- Understanding neural network architecture.
- Implementing forward propagation and backpropagation.
- Understanding activation functions and loss functions.
- Working with NumPy for matrix operations.
- Evaluating model performance.

## Future Improvements

- Experiment with different network architectures.
- Add regularization techniques.
- Experiment with different optimizers.
- Extend the implementation to larger datasets such as MNIST.
