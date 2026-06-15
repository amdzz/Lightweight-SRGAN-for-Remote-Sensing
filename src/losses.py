import torch.nn as nn
from torchvision.models import vgg19


class PerceptualLoss(nn.Module):
    """
    VGG19-based perceptual loss.

    Compares feature activations of `sr` and `hr` images at an intermediate
    VGG19 layer (features[:36], pre-trained on ImageNet) using MSE. The VGG
    backbone is frozen (requires_grad=False) and used only for feature
    extraction -- it is not trained.
    """

    def __init__(self, device):
        super().__init__()
        vgg = vgg19(weights="IMAGENET1K_V1").features[:36].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.to(device)
        self.criterion = nn.MSELoss()

    def forward(self, sr, hr):
        sr_features = self.vgg(sr)
        hr_features = self.vgg(hr)
        return self.criterion(sr_features, hr_features)


def get_loss_functions(device):
    """
    Builds the three loss callables used during GAN training.

    Args:
        device: torch device the perceptual loss's VGG backbone should
            live on.

    Returns:
        (content_criterion, adversarial_criterion, perceptual_loss_fn)

        - content_criterion: nn.L1Loss() -- pixel-wise loss between SR/HR.
        - adversarial_criterion: nn.BCEWithLogitsLoss() -- for the
          discriminator's real/fake predictions.
        - perceptual_loss_fn: PerceptualLoss instance, already moved to
          `device`. Callable as perceptual_loss_fn(sr, hr).

    Usage:
        content_criterion, adversarial_criterion, perceptual_loss_fn = \\
            get_loss_functions(device)
    """
    content_criterion = nn.L1Loss()
    adversarial_criterion = nn.BCEWithLogitsLoss()
    perceptual_loss_fn = PerceptualLoss(device)

    return content_criterion, adversarial_criterion, perceptual_loss_fn
