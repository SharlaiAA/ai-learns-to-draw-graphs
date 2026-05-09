import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io
from sympy import sympify, lambdify, symbols


class Layer:

    def __init__(self, n_neurons: int):
        self.n_neurons = n_neurons

        self.w1 = np.random.randn(n_neurons, 1) * 0.5
        self.b1 = np.zeros((n_neurons, 1))

        self.w2 = np.random.randn(1, n_neurons) * 0.5
        self.b2 = 0.0
    
    def forward(self, x):
        self.x = x
        self.z1 = self.w1 @ x.T + self.b1
        self.a1 = np.maximum(0, self.z1)
        self.z2 = self.w2 @ self.a1 + self.b2
        return self.z2.flatten()
    
    def MSELoss(self, y, target):
        return np.mean((y - target) ** 2)
    
    def MSEderivative(self, y, target, l):
        return 2 * (y - target) / l
    
    def train(self, x, y, epochs=1000, lr=0.01):
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)

        for epoch in range(epochs):
            self.z1 = self.w1 @ x.T + self.b1
            self.a1 = np.maximum(0, self.z1)
            self.z2 = self.w2 @ self.a1 + self.b2

            y_pred = self.z2.T

            loss = self.MSELoss(y_pred, y)

            dloss = self.MSEderivative(y_pred, y, len(x))
            dw2 = dloss.T @ self.a1.T
            db2 = np.sum(dloss)

            da1 = self.w2.T @ dloss.T
            dz1 = da1 * (self.z1 > 0)
            dw1 = dz1 @ x
            db1 = np.sum(dz1, axis=1, keepdims=True)

            self.w2 -= lr * dw2
            self.b2 -= lr * db2
            self.w1 -= lr * dw1
            self.b1 -= lr * db1

            if epoch % 200 == 0:
                print(f'EPOCH: {epoch} --- LOSS: {loss:.4f}')


def train_and_draw(function: str, n_neurons: int, n_epochs: int, lr: float) -> bytes:
    x_sym = symbols('x')
    func = lambdify(x_sym, sympify(function), modules='numpy')
    
    x_train = np.random.uniform(-np.pi, np.pi, 200)
    y_train = func(x_train)
    x_test = np.linspace(-np.pi, np.pi, 200)
    
    layer = Layer(n_neurons)
    layer.train(x_train, y_train, n_epochs, lr)
    
    y_pred = layer.forward(x_test.reshape(-1, 1))
    
    # График
    plt.plot(x_test, func(x_test), 'b-', label=f'Истинная: {function}', linewidth=2, alpha=0.5)
    plt.plot(x_test, y_pred, 'r-', label='Предсказание сети', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('function(x)')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150)
    buf.seek(0)
    plt.close()
    return buf.getvalue()