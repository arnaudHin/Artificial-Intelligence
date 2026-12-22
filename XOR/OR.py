"""OR gate: logistic regression trained with batch gradient descent.

Run: python OR.py
Outputs are written to outputs/OR/.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED, SAMPLES_PER_CORNER, NOISE, EPOCHS, LR = 7, 250, 0.08, 2500, 0.15
OUT = Path(__file__).parent / "outputs" / "OR"
OUT.mkdir(parents=True, exist_ok=True)


def make_data(seed=SEED, n_per_corner=SAMPLES_PER_CORNER, noise=NOISE):
    rng = np.random.default_rng(seed)
    corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    labels = np.array([0., 1., 1., 1.])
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


def main():
    X, y = make_data()
    Xtr, ytr, Xte, yte = split_data(X, y)
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, .1, 2)
    b = 0.
    losses, snapshots = [], []

    for epoch in range(EPOCHS):
        p = sigmoid(Xtr @ w + b)
        loss = bce(ytr, p)
        losses.append(loss)
        dw = Xtr.T @ (p - ytr) / len(ytr)
        db = np.mean(p - ytr)
        w -= LR * dw
        b -= LR * db
        if epoch in (0, 9, 49, 199, 999, EPOCHS - 1):
            snapshots.append((epoch + 1, w.copy(), float(b)))

    test_prob = sigmoid(Xte @ w + b)
    acc = np.mean((test_prob >= .5) == yte)
    print(f"OR test accuracy: {acc:.3f}; final train loss: {losses[-1]:.5f}")
    for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        print(f"({x1}, {x2}) -> {sigmoid(np.array([x1, x2]) @ w + b):.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, alpha=.35, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, alpha=.35, label="class 1")
    ax.set(
        xlabel="$x_1$", ylabel="$x_2$",
        title="OR — continuous samples around truth-table corners"
    )
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "dataset.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses)
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="OR — training loss")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "loss.png", dpi=160)
    plt.close(fig)

    xx, yy = np.meshgrid(np.linspace(0, 1, 250), np.linspace(0, 1, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = sigmoid(grid @ w + b).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, zz, levels=[0, .5, 1], alpha=.22)
    ax.scatter(Xte[yte == 0, 0], Xte[yte == 0, 1], s=12, label="test 0")
    ax.scatter(Xte[yte == 1, 0], Xte[yte == 1, 1], s=12, label="test 1")
    ax.contour(xx, yy, zz, levels=[.5], colors="black")
    ax.set(xlabel="$x_1$", ylabel="$x_2$", title="OR — learned linear decision boundary")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "decision_boundary.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (epoch, wi, bi) in zip(axes.flat, snapshots):
        zz = sigmoid(grid @ wi + bi).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=[0, .5, 1], alpha=.22)
        ax.contour(xx, yy, zz, levels=[.5], colors="black")
        ax.set_title(f"Epoch {epoch}")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.15)
    fig.suptitle("OR — decision boundary during training")
    fig.tight_layout()
    fig.savefig(OUT / "training_evolution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
