"""Basic neural network from scratch (NumPy only) to classify handwritten digits.

Architecture: 64 inputs -> 32 hidden (ReLU) -> 10 outputs (Softmax)
Loss: cross-entropy | Optimiser: mini-batch gradient descent
The scikit-learn library is used ONLY to load the digits dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

np.random.seed(42)


# 1. Data

def load_data():
    digits = load_digits()                 # 1797 images, 8x8 pixels
    X = digits.data / 16.0                 # scale pixels from 0-16 to 0-1
    y = digits.target

    idx = np.random.permutation(len(X))    # shuffle
    X, y = X[idx], y[idx]

    split = int(0.8 * len(X))              # 80% train, 20% test
    return X[:split], y[:split], X[split:], y[split:]


def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]



def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# 3. Neural network

class NeuralNetwork:
    def __init__(self, n_input=64, n_hidden=32, n_output=10, lr=0.1):
        # He initialisation works well with ReLU
        self.W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2 / n_input)
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = np.random.randn(n_hidden, n_output) * np.sqrt(2 / n_hidden)
        self.b2 = np.zeros((1, n_output))
        self.lr = lr

    def forward(self, X):
        """Forward propagation."""
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2

    def compute_loss(self, probs, Y):
        """Cross-entropy loss."""
        return -np.mean(np.sum(Y * np.log(probs + 1e-9), axis=1))

    def backward(self, X, Y):
        """Backpropagation + gradient descent update."""
        m = X.shape[0]

        dZ2 = (self.A2 - Y) / m
        dW2 = self.A1.T @ dZ2
        db2 = dZ2.sum(axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(self.Z1)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0, keepdims=True)

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)


# 4. Training

def train(model, X_train, y_train, X_test, y_test, epochs=100, batch_size=32):
    Y_train = one_hot(y_train)
    history = {"loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        order = np.random.permutation(len(X_train))
        for start in range(0, len(X_train), batch_size):
            batch = order[start:start + batch_size]
            model.forward(X_train[batch])
            model.backward(X_train[batch], Y_train[batch])

        probs = model.forward(X_train)
        loss = model.compute_loss(probs, Y_train)
        train_acc = model.accuracy(X_train, y_train)
        test_acc = model.accuracy(X_test, y_test)

        history["loss"].append(loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | "
                  f"Train acc: {train_acc:.2%} | Test acc: {test_acc:.2%}")

    return history


# 5. Visualisation

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history["loss"], color="tab:red")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["test_acc"], label="Test")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig("training_curves.png", dpi=150)


def plot_predictions(model, X_test, y_test, n=10):
    preds = model.predict(X_test[:n])
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))

    for ax, img, true, pred in zip(axes.ravel(), X_test[:n], y_test[:n], preds):
        ax.imshow(img.reshape(8, 8), cmap="gray_r")
        color = "green" if true == pred else "red"
        ax.set_title(f"True: {true} | Pred: {pred}", color=color, fontsize=10)
        ax.axis("off")

    fig.suptitle("Sample predictions (green = correct, red = wrong)")
    fig.tight_layout()
    fig.savefig("predictions.png", dpi=150)


# 6. Main

def main():
    X_train, y_train, X_test, y_test = load_data()
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}\n")

    model = NeuralNetwork(n_input=64, n_hidden=32, n_output=10, lr=0.1)
    history = train(model, X_train, y_train, X_test, y_test, epochs=100)

    print(f"\nFinal test accuracy: {model.accuracy(X_test, y_test):.2%}")

    plot_history(history)
    plot_predictions(model, X_test, y_test)
    print("Saved: training_curves.png and predictions.png")
    plt.show()

if __name__ == "__main__":
    main()