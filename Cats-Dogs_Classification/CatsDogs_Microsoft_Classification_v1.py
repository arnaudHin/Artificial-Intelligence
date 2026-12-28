"""Cats vs Dogs CNN baseline (v1, PyTorch).

Run from this directory, with PetImages/Dog and PetImages/Cat available:
    python CatsDogs_Microsoft_Classification_v1.py

The test set is held out and evaluated only after training.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch import nn

from open_ds import load_and_prepare_dataset, make_dataloaders


# -----------------------------------------------------------------------------
# Experiment configuration: edit these values between training iterations.
# -----------------------------------------------------------------------------
DATA_DIR = "PetImages"
IMAGE_SIZE = (100, 100)
COLOR_MODE = "grayscale"  # Set to "rgb" for color images.
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 1e-3
AUGMENT = False            # Random horizontal flip, applied to train only.
SHUFFLE_TRAIN = False
RANDOM_SEED = 42
MODEL_PATH = "CatDogs_microsoft_v1.pth"
CLASS_NAMES = ["Dog", "Cat"]  # Dog=0, Cat=1.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CatsDogsCNN(nn.Module):
    """Original CNN architecture; input channel count follows color_mode."""

    def __init__(self, color_mode: str = "grayscale"):
        super().__init__()
        if color_mode not in {"grayscale", "rgb"}:
            raise ValueError("color_mode must be 'grayscale' or 'rgb'")
        in_channels = 1 if color_mode == "grayscale" else 3
        self.color_mode = color_mode

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Infer the flattened size from a dummy tensor, avoiding hard-coded
        # assumptions if IMAGE_SIZE is changed later.
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMAGE_SIZE[1], IMAGE_SIZE[0])
            flattened_size = self.features(dummy).flatten(1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 64),
            nn.Linear(64, 1),  # One logit for binary classification.
        )

    def forward(self, x):
        """Return raw logits (before sigmoid), shape (batch_size,)."""
        return self.classifier(self.features(x)).squeeze(1)


def create_model(color_mode: str = COLOR_MODE) -> CatsDogsCNN:
    """The color_mode argument determines the CNN input channels (1 or 3)."""
    return CatsDogsCNN(color_mode=color_mode)


def run_epoch(model, dataloader, criterion, optimizer=None, device=DEVICE):
    """Run one training or validation epoch and return average loss/accuracy."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            predictions = (torch.sigmoid(logits) >= 0.5).long()
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels.long()).sum().item()
            total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


def train_model(
    model,
    train_loader,
    val_loader,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    device=DEVICE,
):
    """Train with Adam/BCEWithLogitsLoss; return model and metric history."""
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(epochs):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer=optimizer, device=device
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, optimizer=None, device=device
        )
        history["loss"].append(train_loss)
        history["accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.4f} | "
            f"val loss={val_loss:.4f}, acc={val_accuracy:.4f}"
        )

    return model, history


def plot_training_history(history) -> None:
    """Plot train/validation loss and accuracy across epochs."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary cross-entropy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["accuracy"], marker="o", label="Train")
    axes[1].plot(epochs, history["val_accuracy"], marker="o", label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    plt.show()


@torch.no_grad()
def evaluate_test_set(model, test_loader, device=DEVICE) -> dict:
    """Evaluate the held-out test set and display classification metrics."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    all_labels, all_probabilities = [], []

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels_device)
        probabilities = torch.sigmoid(logits)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        all_labels.append(labels.numpy())
        all_probabilities.append(probabilities.cpu().numpy())

    y_true = np.concatenate(all_labels).astype(np.int64)
    probabilities = np.concatenate(all_probabilities).reshape(-1)
    y_pred = (probabilities >= 0.5).astype(np.int64)
    test_loss = total_loss / total_samples
    test_accuracy = float(np.mean(y_true == y_pred))

    print(f"\nTest loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0
    ))

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(cmap="Blues")
    plt.title("Confusion matrix - test set")
    plt.tight_layout()
    plt.show()

    return {
        "loss": test_loss,
        "accuracy": test_accuracy,
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities,
    }


@torch.no_grad()
def predict_result(model, image, true_label=None, show=True, device=DEVICE) -> dict:
    """Forward pass for one preprocessed HWC or CHW image, or a batch of one."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3:
        # Dataset loader exposes HWC; accept CHW as well for direct PyTorch use.
        if image.shape[-1] in (1, 3):
            image = np.transpose(image, (2, 0, 1))
        image = image[np.newaxis, ...]
    elif image.ndim == 4 and image.shape[-1] in (1, 3):
        image = np.transpose(image, (0, 3, 1, 2))

    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("image must have shape HWC, CHW, NHWC or NCHW (batch size 1)")
    if image.max() > 1.0:
        image = image / 255.0

    model.eval()
    tensor = torch.from_numpy(np.ascontiguousarray(image)).float().to(device)
    probability_cat = float(torch.sigmoid(model(tensor))[0].item())

    # Binary one-logit output: threshold probability, never argmax.
    predicted_label = int(probability_cat >= 0.5)
    result = {
        "true_label": true_label,
        "predicted_label": predicted_label,
        "predicted_class": CLASS_NAMES[predicted_label],
        "probability_cat": probability_cat,
        "probability_dog": 1.0 - probability_cat,
    }
    print(
        f"Prediction: {result['predicted_class']} | "
        f"P(Dog)={result['probability_dog']:.3f}, "
        f"P(Cat)={probability_cat:.3f}"
    )
    if true_label is not None:
        print(f"Ground truth: {CLASS_NAMES[int(true_label)]}")
    if show:
        display_image = image[0]
        if display_image.shape[0] == 1:
            display_image = display_image[0]
            plt.imshow(display_image, cmap="gray")
        else:
            plt.imshow(np.transpose(display_image, (1, 2, 0)))
        plt.title(f"Predicted: {result['predicted_class']}")
        plt.axis("off")
        plt.show()
    return result


def main() -> None:
    set_reproducibility()
    splits = load_and_prepare_dataset(
        data_dir=DATA_DIR,
        image_size=IMAGE_SIZE,
        color_mode=COLOR_MODE,
        test_size=0.15,
        val_size=0.15,
        random_state=RANDOM_SEED,
    )
    train_loader, val_loader, test_loader = make_dataloaders(
        splits,
        batch_size=BATCH_SIZE,
        augment=AUGMENT,
        shuffle_train=SHUFFLE_TRAIN,
    )

    model = create_model(color_mode=COLOR_MODE)
    model.to(DEVICE)
    print(f"Device: {DEVICE}")
    print(f"Input channels: {1 if COLOR_MODE == 'grayscale' else 3}")
    print(model)

    model, history = train_model(
        model, train_loader, val_loader,
        epochs=EPOCHS, learning_rate=LEARNING_RATE, device=DEVICE
    )
    plot_training_history(history)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "color_mode": COLOR_MODE,
            "image_size": IMAGE_SIZE,
            "class_names": CLASS_NAMES,
        },
        MODEL_PATH,
    )
    print(f"Model saved to: {Path(MODEL_PATH).resolve()}")

    # The test set is not used during fitting or validation/model selection.
    evaluate_test_set(model, test_loader, device=DEVICE)


if __name__ == "__main__":
    main()