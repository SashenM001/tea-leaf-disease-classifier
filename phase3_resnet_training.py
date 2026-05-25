#!/usr/bin/env python3
"""
Phase 3: ResNet Model Development and Training
Transfer learning approach using pre-trained ResNet50
"""

import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("PHASE 3: RESNET MODEL DEVELOPMENT AND TRAINING")
print("=" * 70)

# ============================================================================
# 1. SETUP AND LOAD DATA
# ============================================================================
print("\n" + "-" * 70)
print("SETTING UP ENVIRONMENT")
print("-" * 70)

OUTPUT_PATH = Path("/Users/sashend/Desktop/NN Assignment 2")
CHECKPOINT_DIR = OUTPUT_PATH / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Set seeds
np.random.seed(42)
torch.manual_seed(42)

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")

# Load data structures from Phase 1
print("\nLoading Phase 1 data structures...")
with open(OUTPUT_PATH / "phase1_data.pkl", "rb") as f:
    data = pickle.load(f)

train_paths = data['train_paths']
val_paths = data['val_paths']
test_paths = data['test_paths']
train_labels = data['train_labels']
val_labels = data['val_labels']
test_labels = data['test_labels']
CLASS_NAMES = data['CLASS_NAMES']
BATCH_SIZE = data['BATCH_SIZE']
IMAGE_SIZE = data['IMAGE_SIZE']
IMAGENET_MEAN = data['IMAGENET_MEAN']
IMAGENET_STD = data['IMAGENET_STD']

print(f"✓ Loaded data structures")
print(f"  Train samples: {len(train_paths)}")
print(f"  Val samples: {len(val_paths)}")
print(f"  Test samples: {len(test_paths)}")

# Recreate transforms and datasets
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class TeaLeafDataset(Dataset):
    """Custom Dataset for Tea Leaf Disease Images"""
    
    def __init__(self, image_paths, labels, transforms=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transforms = transforms
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224))
        
        if self.transforms:
            image = self.transforms(image)
        
        return image, label

# Create transforms (same as VGG for fair comparison)
train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# Create datasets and loaders
train_dataset = TeaLeafDataset(train_paths, train_labels, transforms=train_transforms)
val_dataset = TeaLeafDataset(val_paths, val_labels, transforms=val_test_transforms)
test_dataset = TeaLeafDataset(test_paths, test_labels, transforms=val_test_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")

# ============================================================================
# 2. DEFINE RESNET MODEL WITH TRANSFER LEARNING
# ============================================================================
print("\n" + "-" * 70)
print("LOADING PRE-TRAINED RESNET50 MODEL")
print("-" * 70)

from torchvision import models

# Load pre-trained ResNet50
resnet50 = models.resnet50(pretrained=True)
print("✓ ResNet50 model loaded with ImageNet pre-trained weights")

# Freeze early layers (layer1 and earlier parts)
print("\nFreezing feature extraction layers...")
for param in resnet50.layer1.parameters():
    param.requires_grad = False
for param in resnet50.layer2.parameters():
    param.requires_grad = False

# Count trainable parameters
frozen_params = sum(p.numel() for l in [resnet50.conv1, resnet50.bn1, resnet50.layer1, resnet50.layer2] 
                    for p in l.parameters() if not p.requires_grad)
trainable_params = sum(p.numel() for p in resnet50.parameters() if p.requires_grad)

print(f"  Frozen parameters: {frozen_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")

# Replace final fully connected layer for 3 classes
num_features = resnet50.fc.in_features
resnet50.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(512, len(CLASS_NAMES))
)

resnet50 = resnet50.to(DEVICE)

print(f"\nModified classifier for {len(CLASS_NAMES)} classes")
print("Model architecture:")
print(f"  - Layer 1 & 2: frozen")
print(f"  - Layer 3 & 4: trainable")
print(f"  - Classifier layers: trainable")
print(f"  - Output units: {len(CLASS_NAMES)}")

# ============================================================================
# 3. TRAINING CONFIGURATION (same as VGG for fair comparison)
# ============================================================================
print("\n" + "-" * 70)
print("TRAINING CONFIGURATION")
print("-" * 70)

# Class weights for imbalanced dataset (same as VGG)
class_counts = np.array([79, 79, 99])
class_weights = torch.tensor((1 - (class_counts / class_counts.sum())) * 3, dtype=torch.float32)
class_weights = class_weights / class_weights.sum() * len(CLASS_NAMES)
class_weights = class_weights.to(DEVICE)

print(f"\nClass weights: {class_weights.cpu().numpy()}")

# Hyperparameters (same as VGG for fair comparison)
LEARNING_RATE = 1e-4
EPOCHS = 30
WEIGHT_DECAY = 1e-5

# Loss and optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(resnet50.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# Learning rate scheduler
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

print(f"\nHyperparameters (same as VGG for fair comparison):")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Optimizer: Adam")
print(f"  Loss: CrossEntropyLoss (weighted)")
print(f"  Weight decay: {WEIGHT_DECAY}")
print(f"  LR Scheduler: StepLR (step=10, gamma=0.5)")

# ============================================================================
# 4. TRAINING FUNCTION
# ============================================================================
def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': running_loss / (pbar.n + 1), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# ============================================================================
# 5. TRAINING LOOP
# ============================================================================
print("\n" + "-" * 70)
print("TRAINING RESNET50 MODEL")
print("-" * 70)

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

best_val_acc = 0.0
best_model_path = CHECKPOINT_DIR / "resnet50_best.pth"

print("\nStarting training loop...\n")

for epoch in range(EPOCHS):
    print(f"Epoch [{epoch+1}/{EPOCHS}]", end=" | ")
    
    # Train
    train_loss, train_acc = train_epoch(resnet50, train_loader, criterion, optimizer, DEVICE)
    
    # Validate
    val_loss, val_acc = validate_epoch(resnet50, val_loader, criterion, DEVICE)
    
    # Update learning rate
    scheduler.step()
    
    # Store history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | " + 
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(resnet50.state_dict(), best_model_path)
        print(f"  → Best model saved! (Val Acc: {val_acc:.2f}%)")

print("\n✓ Training complete!")
print(f"Best validation accuracy: {best_val_acc:.2f}%")

# ============================================================================
# 6. EVALUATE ON TEST SET
# ============================================================================
print("\n" + "-" * 70)
print("EVALUATING ON TEST SET")
print("-" * 70)

# Load best model
resnet50.load_state_dict(torch.load(best_model_path))

test_loss, test_acc = validate_epoch(resnet50, test_loader, criterion, DEVICE)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f}%")

# ============================================================================
# 7. COMPUTE DETAILED METRICS
# ============================================================================
print("\n" + "-" * 70)
print("COMPUTING DETAILED METRICS")
print("-" * 70)

from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

all_preds = []
all_labels = []
all_probs = []

resnet50.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = resnet50(images)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

# Classification report
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

# Per-class metrics
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None)
print("\nPer-Class Metrics:")
for i, class_name in enumerate(CLASS_NAMES):
    print(f"  {class_name:15}: Precision={precision[i]:.4f} | Recall={recall[i]:.4f} | F1={f1[i]:.4f}")

# ============================================================================
# 8. SAVE RESULTS
# ============================================================================
print("\n" + "-" * 70)
print("SAVING RESULTS")
print("-" * 70)

# Save training history
history_path = OUTPUT_PATH / "resnet50_history.pkl"
with open(history_path, "wb") as f:
    pickle.dump(history, f)
print(f"✓ Training history saved")

# Save metrics
metrics = {
    'model_name': 'ResNet50',
    'test_loss': test_loss,
    'test_accuracy': test_acc,
    'best_val_accuracy': best_val_acc,
    'precision': precision,
    'recall': recall,
    'f1': f1,
    'confusion_matrix': cm,
    'predictions': all_preds,
    'labels': all_labels,
    'probabilities': all_probs,
    'class_names': CLASS_NAMES,
    'history': history
}

metrics_path = OUTPUT_PATH / "resnet50_metrics.pkl"
with open(metrics_path, "wb") as f:
    pickle.dump(metrics, f)
print(f"✓ Metrics saved")

# Save final model
final_model_path = OUTPUT_PATH / "resnet50_final.pth"
torch.save(resnet50.state_dict(), final_model_path)
print(f"✓ Final model saved")

# ============================================================================
# 9. PLOT TRAINING CURVES
# ============================================================================
print("\n" + "-" * 70)
print("GENERATING VISUALIZATIONS")
print("-" * 70)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
ax1.plot(history['train_acc'], 'b-', label='Train', linewidth=2)
ax1.plot(history['val_acc'], 'r-', label='Validation', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('ResNet50 - Training & Validation Accuracy', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(history['train_loss'], 'b-', label='Train', linewidth=2)
ax2.plot(history['val_loss'], 'r-', label='Validation', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax2.set_ylabel('Loss', fontsize=12, fontweight='bold')
ax2.set_title('ResNet50 - Training & Validation Loss', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_PATH / "05_resnet50_training_curves.png", dpi=150, bbox_inches='tight')
print("✓ Training curves saved as '05_resnet50_training_curves.png'")
plt.close()

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, cmap='Blues', aspect='auto')
ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
ax.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax.set_title('ResNet50 - Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')
ax.set_xticks(range(len(CLASS_NAMES)))
ax.set_yticks(range(len(CLASS_NAMES)))
ax.set_xticklabels(CLASS_NAMES, rotation=45)
ax.set_yticklabels(CLASS_NAMES)

# Add values in cells
for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        text = ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontweight='bold')

plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "06_resnet50_confusion_matrix.png", dpi=150, bbox_inches='tight')
print("✓ Confusion matrix saved as '06_resnet50_confusion_matrix.png'")
plt.close()

# ============================================================================
# 10. SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("✅ PHASE 3 COMPLETE - RESNET50 MODEL TRAINED AND EVALUATED")
print("=" * 70)

print("\n📊 FINAL RESULTS:")
print(f"  Test Accuracy: {test_acc:.2f}%")
print(f"  Test Loss: {test_loss:.4f}")
print(f"  Best Validation Accuracy: {best_val_acc:.2f}%")

print("\n🔧 MODEL CONFIGURATION:")
print(f"  Architecture: ResNet50 (pre-trained on ImageNet)")
print(f"  Feature extractor: Layer 1 & 2 frozen, Layer 3 & 4 trainable")
print(f"  Classifier: Modified for 3 classes")
print(f"  Optimizer: Adam (lr={LEARNING_RATE})")
print(f"  Loss function: CrossEntropyLoss (weighted)")
print(f"  Epochs: {EPOCHS}")

print("\n📁 OUTPUT FILES:")
print(f"  ✓ resnet50_best.pth - Best model checkpoint")
print(f"  ✓ resnet50_final.pth - Final trained model")
print(f"  ✓ resnet50_history.pkl - Training history")
print(f"  ✓ resnet50_metrics.pkl - Detailed metrics")
print(f"  ✓ 05_resnet50_training_curves.png - Training curves")
print(f"  ✓ 06_resnet50_confusion_matrix.png - Confusion matrix")

print("\n" + "=" * 70)
print("Ready for Phase 4: Model Comparison and Report Generation")
print("=" * 70)
