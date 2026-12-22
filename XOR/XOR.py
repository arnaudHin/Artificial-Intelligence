"""XOR gate: a 2-8-1 MLP trained from scratch with backpropagation.

Run: python XOR.py
Outputs are written to outputs/XOR/.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED, SAMPLES_PER_CORNER, NOISE, EPOCHS, LR = 11, 250, 0.08, 5000, 0.8
HIDDEN = 8
OUT = Path(__file__).parent / "outputs" / "XOR"
OUT.mkdir(parents=True, exist_ok=True)


def make_data(seed=SEED, n_per_corner=SAMPLES_PER_CORNER, noise=NOISE):
    rng = np.random.default_rng(seed)
    corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    labels = np.array([0., 1., 1., 0.])
    X = np.vstack([
        np.clip(c + rng.normal(0, noise, (n_per_corner, 2)), 0, 1)
        for c in corners
    ])
    y = np.repeat(labels, n_per_corner)
    order = rng.permutation(len(y))
    return X[order], y[order]


def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1. / (1. + np.exp(-z))


def bce(y, p):
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def split_data(X, y, seed=SEED):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in (0., 1.):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(.2 * len(idx)))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return X[train], y[train], X[test], y[test]


def forward(X, params):
    W1, b1, W2, b2 = params
    A1 = sigmoid(X @ W1 + b1)
    A2 = sigmoid(A1 @ W2 + b2)
    return A1, A2


def loss_and_gradients(X, y, params):
    W1, b1, W2, b2 = params
    A1, A2 = forward(X, params)
    n = len(y)
    loss = bce(y, A2[:, 0])

    # With sigmoid output + binary cross-entropy: dZ2 = (A2 - y) / N.
    dZ2 = (A2 - y[:, None]) / n
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0)
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * A1 * (1 - A1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0)
    return loss, (dW1, db1, dW2, db2)


def finite_difference_check(X, y, params, eps=1e-5):
    _, grads = loss_and_gradients(X[:8], y[:8], params)
    arrays = [a.copy() for a in params]
    checks = []
    for pi, grad in enumerate(grads):
        idx = tuple(0 for _ in grad.shape)
        plus = [a.copy() for a in arrays]
        minus = [a.copy() for a in arrays]
        plus[pi][idx] += eps
        minus[pi][idx] -= eps
        lp = loss_and_gradients(X[:8], y[:8], plus)[0]
        lm = loss_and_gradients(X[:8], y[:8], minus)[0]
        numerical = (lp - lm) / (2 * eps)
        checks.append((float(grad[idx]), float(numerical)))
    return checks


def main():
    X, y = make_data()
    Xtr, ytr, Xte, yte = split_data(X, y)
    rng = np.random.default_rng(SEED)
    params = [
        rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)),
        np.zeros(HIDDEN),
        rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 1)),
        np.zeros(1),
    ]
    print("Gradient check (analytic, numerical):",
          finite_difference_check(Xtr, ytr, params))

    losses, snapshots = [], []
    for epoch in range(EPOCHS):
        loss, grads = loss_and_gradients(Xtr, ytr, params)
        losses.append(loss)
        params = [p - LR * g for p, g in zip(params, grads)]
        if epoch in (0, 9, 49, 199, 999, 2499, EPOCHS - 1):
            snapshots.append((epoch + 1, [p.copy() for p in params]))

    _, test_prob = forward(Xte, params)
    acc = np.mean((test_prob[:, 0] >= .5) == yte)
    print(f"XOR test accuracy: {acc:.3f}; final train loss: {losses[-1]:.5f}")
    for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        _, prob = forward(np.array([[x1, x2]], float), params)
        print(f"({x1}, {x2}) -> {prob[0, 0]:.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, alpha=.35, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, alpha=.35, label="class 1")
    ax.set(
        xlabel="$x_1$", ylabel="$x_2$",
        title="XOR — continuous samples around truth-table corners"
    )
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "dataset.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses)
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="XOR — training loss")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "loss.png", dpi=160)
    plt.close(fig)

    xx, yy = np.meshgrid(np.linspace(0, 1, 250), np.linspace(0, 1, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    _, prob = forward(grid, params)
    zz = prob.reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, zz, levels=[0, .5, 1], alpha=.22)
    ax.contour(xx, yy, zz, levels=[.5], colors="black")
    ax.scatter(Xte[yte == 0, 0], Xte[yte == 0, 1], s=12, label="test 0")
    ax.scatter(Xte[yte == 1, 0], Xte[yte == 1, 1], s=12, label="test 1")
    ax.set(xlabel="$x_1$", ylabel="$x_2$", title="XOR — nonlinear decision boundary")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "decision_boundary.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (epoch, saved) in zip(axes.flat, snapshots):
        _, p = forward(grid, saved)
        z = p.reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[0, .5, 1], alpha=.22)
        ax.contour(xx, yy, z, levels=[.5], colors="black")
        ax.set_title(f"Epoch {epoch}")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.15)
    fig.suptitle("XOR — decision boundary during training")
    fig.tight_layout()
    fig.savefig(OUT / "training_evolution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
