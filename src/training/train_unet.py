# src/training/train_unet.py (v4 - 77-channel input)

import torch
import os
import sys
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import joblib
import numpy as np
import pandas as pd
import time
import datetime
from torch.amp import GradScaler, autocast # Use torch.amp
from sklearn.metrics import f1_score

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import Dataset and Model
try:
    # Import the new dataset and the TOTAL_FEATURES constant
    from src.data_utils.patch_feature_dataset import PatchFeatureDataset, TOTAL_FEATURES
    from src.models.unet_spatial import UNet # Correct import
except ImportError as e:
    print(f"ERROR: Could not import required modules: {e}")
    sys.exit(1)

# --- Configuration ---
CONFIG = {
    "FOLD_TO_TRAIN": 0,
    "EPOCHS": 50, 
    "BATCH_SIZE": 16, # You may need to LOWER this (e.g., to 8 or 4) if 77 channels cause memory issues
    "LEARNING_RATE": 1e-4,
    "WEIGHT_DECAY": 1e-5,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    # =========================================================================
    # THIS IS THE CHANGE: Use 77 input channels
    # =========================================================================
    "INPUT_CHANNELS": TOTAL_FEATURES, # 77
    # =========================================================================
    "NUM_CLASSES": 4, # 4 classes (remapped 0-3)
    "PATCH_SIZE": 128,
    "USE_AMP": True, 
    "MODEL_SAVE_DIR": os.path.join(project_root, 'results', 'models'),
    "TRAIN_MANIFEST": os.path.join(project_root, f'train_fold_{0}.csv'),
    "VAL_MANIFEST": os.path.join(project_root, f'val_fold_{0}.csv'),
}

# --- Loss Function (Dice + Focal) ---
class DiceLoss(nn.Module):
    """Standard Dice Loss implementation."""
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.num_classes = CONFIG["NUM_CLASSES"]

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets = targets.long()
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        probs_flat = probs.view(probs.size(0), self.num_classes, -1)
        targets_flat = targets_one_hot.view(targets_one_hot.size(0), self.num_classes, -1)

        intersection = (probs_flat * targets_flat).sum(2)
        denominator = probs_flat.sum(2) + targets_flat.sum(2)

        dice_score = (2. * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return dice_loss

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        targets = targets.long()
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
     def __init__(self, alpha_dice=0.5, alpha_focal=0.5):
         super(CombinedLoss, self).__init__()
         self.dice_loss = DiceLoss()
         self.focal_loss = FocalLoss()
         self.alpha_dice = alpha_dice
         self.alpha_focal = alpha_focal

     def forward(self, inputs, targets):
         focal = self.focal_loss(inputs, targets)
         dice = self.dice_loss(inputs, targets)
         return self.alpha_dice * dice + self.alpha_focal * focal


# --- Training Loop ---
def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc="Training", leave=False)

    for feature_patches, masks in progress_bar:
        feature_patches = feature_patches.to(device)
        masks = masks.to(device) 

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.lower(), enabled=(device == "cuda" and CONFIG["USE_AMP"])):
            outputs = model(feature_patches) 
            loss = criterion(outputs, masks)

        if device == "cuda" and CONFIG["USE_AMP"]:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(loader)

# --- Validation Loop ---
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_masks = [], []
    progress_bar = tqdm(loader, desc="Validation", leave=False)

    with torch.no_grad():
        for feature_patches, masks in progress_bar:
            feature_patches = feature_patches.to(device)
            masks = masks.to(device)

            with autocast(device_type=device.lower(), enabled=(device == "cuda" and CONFIG["USE_AMP"])):
                outputs = model(feature_patches)
                loss = criterion(outputs, masks)

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_masks.append(masks.cpu().numpy())
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = running_loss / len(loader)

    if not all_preds or not all_masks:
         print("Warning: No predictions or masks collected during validation.")
         return avg_loss, 0.0

    all_preds = np.concatenate(all_preds)
    all_masks = np.concatenate(all_masks)

    mask_flat = all_masks.flatten()
    pred_flat = all_preds.flatten()
    labels_to_evaluate = range(CONFIG["NUM_CLASSES"]) # Evaluate on 0, 1, 2, 3

    if len(mask_flat) == 0:
        print("Warning: Flattened mask is empty during validation.")
        return avg_loss, 0.0

    f1_val = f1_score(mask_flat, pred_flat, average='macro', labels=labels_to_evaluate, zero_division=0)

    return avg_loss, f1_val


# --- Main Training Script ---
if __name__ == "__main__":
    start_time = time.time()
    fold = CONFIG["FOLD_TO_TRAIN"]
    print(f"--- Starting U-Net 77-Channel Training for Fold {fold} ---")
    print(f"Using device: {CONFIG['DEVICE']}")

    # --- Create Datasets & DataLoaders ---
    try:
        print(f"Loading training data from: {CONFIG['TRAIN_MANIFEST']}")
        train_dataset = PatchFeatureDataset(
            manifest_path=CONFIG["TRAIN_MANIFEST"],
            patch_size=CONFIG["PATCH_SIZE"],
            apply_augmentation=True
        )
        print(f"Loading validation data from: {CONFIG['VAL_MANIFEST']}")
        val_dataset = PatchFeatureDataset(
            manifest_path=CONFIG["VAL_MANIFEST"],
            patch_size=CONFIG["PATCH_SIZE"],
            apply_augmentation=False
        )
    except FileNotFoundError as e:
         print(f"!!! ERROR creating dataset: {e}"); sys.exit(1)
    except ValueError as e:
         print(f"!!! ERROR creating dataset: {e}"); sys.exit(1)

    # num_workers=0 is often safer on Windows
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=0, pin_memory=(CONFIG['DEVICE']=='cuda'))
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=0, pin_memory=(CONFIG['DEVICE']=='cuda'))
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # --- Initialize Model, Optimizer, Loss, Scaler ---
    # =========================================================================
    # THIS IS THE CHANGE: Initialize with 77 input channels
    # =========================================================================
    model = UNet(in_channels=CONFIG["INPUT_CHANNELS"], out_channels=CONFIG["NUM_CLASSES"]).to(CONFIG["DEVICE"])
    # =========================================================================
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["LEARNING_RATE"], weight_decay=CONFIG["WEIGHT_DECAY"])
    criterion = CombinedLoss()
    scaler = GradScaler(enabled=(CONFIG["DEVICE"] == "cuda" and CONFIG["USE_AMP"]))

    # --- Training Loop ---
    best_val_f1 = -1.0
    patience_counter = 0
    patience_limit = 10

    os.makedirs(CONFIG["MODEL_SAVE_DIR"], exist_ok=True)
    # =========================================================================
    # THIS IS THE CHANGE: Save to a new model file
    # =========================================================================
    model_save_path = os.path.join(CONFIG["MODEL_SAVE_DIR"], f'unet_fold_{fold}_77ch.pth')
    # =========================================================================
    print(f"Model will be saved to: {model_save_path}")


    for epoch in range(CONFIG["EPOCHS"]):
        epoch_start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, CONFIG["DEVICE"])
        val_loss, val_f1 = validate_one_epoch(model, val_loader, criterion, CONFIG["DEVICE"])

        epoch_duration = time.time() - epoch_start_time
        print(f"Epoch {epoch+1}/{CONFIG['EPOCHS']} | Duration: {epoch_duration:.2f}s | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1 (Macro): {val_f1:.4f}")

        if val_f1 > best_val_f1:
            print(f"Validation F1 improved ({best_val_f1:.4f} --> {val_f1:.4f}). Saving model...")
            best_val_f1 = val_f1
            torch.save(model.state_dict(), model_save_path)
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"Validation F1 did not improve. Patience: {patience_counter}/{patience_limit}")
            if patience_counter >= patience_limit:
                print("Early stopping triggered.")
                break

    total_duration = time.time() - start_time
    print(f"\n--- Training Complete for Fold {fold} ---")
    print(f"Total training time: {str(datetime.timedelta(seconds=int(total_duration)))}")
    print(f"Best Validation F1 (Macro): {best_val_f1:.4f}")
    print(f"Model saved to: {model_save_path}")