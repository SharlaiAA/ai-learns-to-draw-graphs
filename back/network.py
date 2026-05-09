import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io


x_train = np.random.uniform(-np.pi, np.pi, 200)
y_train = np.sin(x_train)
x_test = np.linspace(-np.pi, np.pi, 200)


class Layer:

    def __init__(self, n_neurons):
        self.n_neurons = n_neurons

        self.w1 = np.random.randn(n_neurons, 1) * 0.5
        self.b1 = np.zeros((n_neurons, 1))

        self.w2 = np.random.randn(1, n_neurons) * 0.5
        self.b2 = 0.0

    
    def forward(self, x):
        self.x = x

        self.z1 = self.w1 @ x.T + self.b1 # линсумма для скрытого слоя

        # ReLU = ax + b, a=max(лисумм) где-то так
        self.a1 = np.maximum(0, self.z1)

        # второй слой
        self.z2 = self.w2 @ self.a1 + self.b2 # тут получается строка, а не столбец 
        return self.z2.flatten() # правильное транспонирование = столбец
    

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
            dz1 = da1 * (self.z1 > 0) # т.к. ReLU
            dw1 = dz1 @ x
            db1 = np.sum(dz1, axis=1, keepdims=True)

            self.w2 -= lr * dw2
            self.b2 -= lr * db2
            self.w1 -= lr * dw1
            self.b1 -= lr * db1

            if epoch % 200 == 0:
                print(f'EPOCH: {epoch} --- LOSS: {loss:.4f}')

def train_and_draw(n_neurons, n_epochs, lr) -> bytes:
    layer = Layer(n_neurons)
    layer.train(x_train, y_train, n_epochs, lr)

    y_pred = layer.forward(x_test.reshape(-1, 1))

    plt.plot(x_test, np.sin(x_test), 'b-', label='Истинная функция', linewidth=2, alpha=0.5)
    plt.plot(x_test, y_pred, 'r-', label='Предсказание сети', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('sin(x)')

    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150)
    buf.seek(0)

    plt.close()
    return buf.getvalue()


train_and_draw(30, 2000, 0.01)