import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice


class DiceCELoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice = DiceLoss(smooth)
        self.ce = nn.BCEWithLogitsLoss()
    
    def forward(self, pred, target):
        dice_loss = self.dice(pred, target)
        ce_loss = self.ce(pred, target)
        
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        pred_prob = torch.sigmoid(pred)
        
        pt = torch.where(target == 1, pred_prob, 1 - pred_prob)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        
        focal_loss = -alpha_t * (1 - pt) ** self.gamma * torch.log(pt + 1e-8)
        
        return focal_loss.mean()


def get_loss(config):
    loss_name = config.get("name", "DiceCE")
    
    if loss_name == "DiceLoss":
        return DiceLoss()
    elif loss_name == "DiceCE":
        return DiceCELoss(
            dice_weight=config.get("dice_weight", 0.5),
            ce_weight=config.get("ce_weight", 0.5)
        )
    elif loss_name == "FocalLoss":
        return FocalLoss(
            alpha=config.get("alpha", 0.25),
            gamma=config.get("gamma", 2.0)
        )
    else:
        return DiceCELoss()


if __name__ == "__main__":
    loss_fn = DiceCELoss()
    pred = torch.randn(2, 3, 32, 32, 32)
    target = torch.randint(0, 2, (2, 3, 32, 32, 32)).float()
    loss = loss_fn(pred, target)
    print(f"Loss: {loss.item():.4f}")
