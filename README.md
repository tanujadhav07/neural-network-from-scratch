# Neural Network from Scratch (NumPy)

A simple feed-forward neural network built from scratch using only NumPy to classify
handwritten digits (0-9). No machine learning library is used for the model itself.
`scikit-learn` is used only to load the digits dataset.

## Features

- Forward propagation with ReLU and Softmax activation functions
- Cross-entropy loss and accuracy calculation
- Backpropagation and mini-batch gradient descent, written manually
- Train/test split (80% / 20%)
- Visualisation of the training loss, accuracy curves and sample predictions

## Network Architecture

| Layer  | Size | Activation |
|--------|------|------------|
| Input  | 64 (8x8 pixel image) | - |
| Hidden | 32 neurons | ReLU |
| Output | 10 (digits 0-9) | Softmax |

## How It Works

1. **Forward pass:** the input is multiplied by the weights, passed through ReLU, then through Softmax to give a probability for each digit.
2. **Loss:** cross-entropy measures how far the predictions are from the correct labels.
3. **Backpropagation:** gradients of the loss are calculated for every weight and bias.
4. **Update:** weights are adjusted using gradient descent (learning rate 0.1).
5. This is repeated for 100 epochs using mini-batches of 32 samples.

## Results

- Final test accuracy: about 95%
- Training accuracy reaches about 99%, so there is mild overfitting

![Training curves](training_curves.png)
![Sample predictions](predictions.png)

## How to Run

1. Install Python 3.8 or higher.
2. Install the required libraries:

```
python -m pip install numpy matplotlib scikit-learn
```

3. Run the script from this folder:

```
python neural_network.py
```

Two plots are shown and saved as `training_curves.png` and `predictions.png`.

## Tech Stack

- Python 3
- NumPy (the model)
- Matplotlib (visualisation)
- scikit-learn (dataset loading only)

## Possible Improvements

- Add more hidden layers or neurons
- Add regularisation (dropout or L2) to reduce overfitting
- Try other learning rates or optimisers such as momentum or Adam
- Train on the larger MNIST dataset