
import torch
import segmentation_models_pytorch as smp

ENCODER = "resnet34"


def build_model(pretrained=True):
    """
    U-Net with ResNet34 encoder.
    Input:  [B, 3, 256, 256]
    Output: [B, 3, 256, 256] raw logits
    """
    return smp.Unet(
        encoder_name=ENCODER,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=3
    )


def save_checkpoint(path, model, epoch, val_loss, config):
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "config": config,
        "encoder": ENCODER,
        "classes": ["pet", "background", "border"]
    }, path)


def load_model(path, device="cpu"):
    """
    Rebuild the model and load its trained weights.
    Intended for Person 2's evaluation code.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(device).eval(), checkpoint
