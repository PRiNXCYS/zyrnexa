import os
import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    path
):
    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    torch.save(
        checkpoint,
        path
    )

    print()
    print("Checkpoint saved:")
    print(path)


def load_checkpoint(
    model,
    optimizer,
    path
):
    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    print()
    print("Checkpoint loaded:")
    print(path)

    print(
        f"Epoch: {checkpoint['epoch']}"
    )

    print(
        f"Loss: {checkpoint['loss']:.4f}"
    )

    return checkpoint