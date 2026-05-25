#!/usr/bin/env python3
"""
Phase 1: Data Preparation for Tea Leaf Disease Classification
This script loads, organizes, and prepares data for model training
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from collections import defaultdict
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import warnings

warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

print("=" * 60)
print("PHASE 1: DATA PREPARATION")
print("=" * 60)

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
DATA_PATH = Path("/Users/sashend/Desktop/NN Assignment 2/Data_A2")
OUTPUT_PATH = Path("/Users/sashend/Desktop/NN Assignment 2")

CLASS_NAMES = ['algal leaf', 'brown blight', 'white spot']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

# Image configuration
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224
BATCH_SIZE = 32

print("\n✓ Libraries imported successfully!")
print(f"PyTorch version: {torch.__version__}")
print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")

# ============================================================================
# 2. LOAD AND ANALYZE DATASET
# ============================================================================
print("\n" + "-" * 60)
print("LOADING DATASET")
print("-" * 60)

image_paths = []
labels = []
class_counts = defaultdict(int)

valid_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

for class_name in CLASS_NAMES:
    class_path = DATA_PATH / class_name
    if not class_path.exists():
        print(f"Warning: Class path not found: {class_path}")
        continue
    
    images = [f for f in class_path.glob('*') if f.suffix in valid_extensions]
    
    for img_path in images:
        image_paths.append(str(img_path))
        labels.append(CLASS_TO_IDX[class_name])
        class_counts[class_name] += 1

# Print dataset statistics
print("\nDataset Statistics:")
print("-" * 40)
total_images = 0
for class_name in CLASS_NAMES:
    count = class_counts[class_name]
    percentage = (count / len(image_paths)) * 100 if image_paths else 0
    print(f"{class_name:15} : {count:3} images ({percentage:5.1f}%)")
    total_images += count

print("-" * 40)
print(f"{'Total':15} : {total_images} images")

# ============================================================================
# 3. CREATE STRATIFIED SPLITS
# ============================================================================
print("\n" + "-" * 60)
print("CREATING TRAIN/VAL/TEST SPLITS (70/15/15)")
print("-" * 60)

image_paths = np.array(image_paths)
labels = np.array(labels)

# First split: 70% train, 30% (val+test)
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths, labels, test_size=0.3, random_state=42, stratify=labels
)

# Second split: split the 30% into 50-50 for val and test (15% each)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
)

print("\nTrain/Val/Test Split (70/15/15):")
print("-" * 40)
print(f"Training set   : {len(train_paths)} images ({len(train_paths)/total_images*100:.1f}%)")
print(f"Validation set : {len(val_paths)} images ({len(val_paths)/total_images*100:.1f}%)")
print(f"Test set       : {len(test_paths)} images ({len(test_paths)/total_images*100:.1f}%)")
print(f"Total          : {len(train_paths) + len(val_paths) + len(test_paths)} images")

# Verify stratification
print("\nClass distribution verification:")
print("-" * 40)
for split_name, split_labels in [("Train", train_labels), ("Val", val_labels), ("Test", test_labels)]:
    print(f"\n{split_name}:")
    for idx, class_name in enumerate(CLASS_NAMES):
        count = np.sum(split_labels == idx)
        pct = count / len(split_labels) * 100
        print(f"  {class_name:15}: {count:3} ({pct:5.1f}%)")

# ============================================================================
# 4. VERIFY IMAGE LOADING
# ============================================================================
print("\n" + "-" * 60)
print("VERIFYING IMAGE LOADING")
print("-" * 60)

print("\nTesting image loading...")
for class_name in CLASS_NAMES:
    class_path = DATA_PATH / class_name
    sample_img_path = list(class_path.glob('*'))[0]
    
    try:
        img = Image.open(sample_img_path)
        print(f"{class_name:15}: {img.size} {img.mode}")
    except Exception as e:
        print(f"Error loading {class_name}: {e}")

# ============================================================================
# 5. DEFINE TRANSFORMATIONS
# ============================================================================
print("\n" + "-" * 60)
print("DATA AUGMENTATION CONFIGURATION")
print("-" * 60)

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

print(f"\nImage size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"\nTraining augmentations:")
print(f"  - Horizontal flip (50%)")
print(f"  - Vertical flip (30%)")
print(f"  - Rotation (±20°)")
print(f"  - Color jitter")
print(f"  - Random affine translation")
print(f"  - ImageNet normalization")
print(f"\nVal/Test: No augmentation (only resize + normalization)")

# ============================================================================
# 6. CUSTOM DATASET CLASS
# ============================================================================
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

# ============================================================================
# 7. CREATE DATASETS AND DATALOADERS
# ============================================================================
print("\n" + "-" * 60)
print("CREATING DATASETS AND DATALOADERS")
print("-" * 60)

train_dataset = TeaLeafDataset(train_paths, train_labels, transforms=train_transforms)
val_dataset = TeaLeafDataset(val_paths, val_labels, transforms=val_test_transforms)
test_dataset = TeaLeafDataset(test_paths, test_labels, transforms=val_test_transforms)

print("\nDataset sizes:")
print(f"  Train: {len(train_dataset)}")
print(f"  Val:   {len(val_dataset)}")
print(f"  Test:  {len(test_dataset)}")

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

print(f"\nDataLoader batch size: {BATCH_SIZE}")
print(f"\nTrain batches:  {len(train_loader)}")
print(f"Val batches:    {len(val_loader)}")
print(f"Test batches:   {len(test_loader)}")

# ============================================================================
# 8. VERIFY BATCH LOADING
# ============================================================================
print("\n" + "-" * 60)
print("VERIFYING BATCH LOADING")
print("-" * 60)

images, batch_labels = next(iter(train_loader))
print(f"\nBatch info:")
print(f"  Images shape: {images.shape}")
print(f"  Labels shape: {batch_labels.shape}")
print(f"  Label values: {batch_labels[:5].tolist()}")
print(f"  Label classes: {[IDX_TO_CLASS[l.item()] for l in batch_labels[:5]]}")

# ============================================================================
# 9. VISUALIZE SAMPLES AND DISTRIBUTIONS
# ============================================================================
print("\n" + "-" * 60)
print("GENERATING VISUALIZATIONS")
print("-" * 60)

def denormalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Denormalize image for visualization"""
    image = image.clone()
    for i, (m, s) in enumerate(zip(mean, std)):
        image[i] = image[i] * s + m
    return torch.clamp(image, 0, 1)

# Visualization 1: Sample images
fig, axes = plt.subplots(3, 3, figsize=(12, 10))
fig.suptitle('Sample Images from Training Data', fontsize=16, fontweight='bold')

for i, (img, label) in enumerate(train_loader):
    if i >= 3:
        break
    
    for j in range(3):
        idx = i * 3 + j
        if idx < 9:
            ax = axes[i, j]
            img_denorm = denormalize(img[j])
            img_np = img_denorm.permute(1, 2, 0).numpy()
            ax.imshow(img_np)
            ax.set_title(f"Class: {IDX_TO_CLASS[label[j].item()]}")
            ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '01_sample_images.png'), dpi=150, bbox_inches='tight')
print("✓ Sample images visualization saved as '01_sample_images.png'")
plt.close()

# Visualization 2: Class distribution
set_counts = {
    'Train': np.bincount(train_labels, minlength=len(CLASS_NAMES)),
    'Val': np.bincount(val_labels, minlength=len(CLASS_NAMES)),
    'Test': np.bincount(test_labels, minlength=len(CLASS_NAMES))
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(CLASS_NAMES))
width = 0.25

for i, (set_name, counts) in enumerate(set_counts.items()):
    ax1.bar(x + i * width, counts, width, label=set_name, alpha=0.8)

ax1.set_xlabel('Disease Type', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
ax1.set_title('Class Distribution Across Dataset Splits', fontsize=14, fontweight='bold')
ax1.set_xticks(x + width)
ax1.set_xticklabels(CLASS_NAMES, rotation=15)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

overall_counts = np.array([class_counts[name] for name in CLASS_NAMES])
colors = plt.cm.Set3(np.linspace(0, 1, len(CLASS_NAMES)))
ax2.pie(overall_counts, labels=CLASS_NAMES, autopct='%1.1f%%', colors=colors, startangle=90)
ax2.set_title('Overall Dataset Class Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, '02_class_distribution.png'), dpi=150, bbox_inches='tight')
print("✓ Class distribution visualization saved as '02_class_distribution.png'")
plt.close()

# ============================================================================
# 10. SAVE DATA STRUCTURES (Pickle for later use)
# ============================================================================
print("\n" + "-" * 60)
print("SAVING DATA STRUCTURES")
print("-" * 60)

import pickle

# Note: We save paths and metadata, NOT the DataLoaders (which contain unpicklable objects)
data_structures = {
    'train_paths': train_paths,
    'val_paths': val_paths,
    'test_paths': test_paths,
    'train_labels': train_labels,
    'val_labels': val_labels,
    'test_labels': test_labels,
    'CLASS_NAMES': CLASS_NAMES,
    'CLASS_TO_IDX': CLASS_TO_IDX,
    'IDX_TO_CLASS': IDX_TO_CLASS,
    'BATCH_SIZE': BATCH_SIZE,
    'IMAGE_SIZE': IMAGE_SIZE,
    'IMAGENET_MEAN': IMAGENET_MEAN,
    'IMAGENET_STD': IMAGENET_STD,
}

pickle_path = os.path.join(OUTPUT_PATH, 'phase1_data.pkl')
with open(pickle_path, 'wb') as f:
    pickle.dump(data_structures, f)

print(f"✓ Data structures saved to 'phase1_data.pkl'")

# ============================================================================
# 11. FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("✅ PHASE 1 COMPLETE - DATA PREPARATION VALIDATED")
print("=" * 60)

print("\n✓ COMPLETED TASKS:")
print("  [✓] Loaded all images from dataset")
print("  [✓] Created stratified train/val/test splits (70/15/15)")
print("  [✓] Implemented data augmentation pipeline")
print("  [✓] Created PyTorch datasets and dataloaders")
print("  [✓] Verified data loading and batch processing")
print("  [✓] Generated sample visualizations")
print("  [✓] Saved data structures for Phase 2")

print("\n📊 DATASET STATISTICS:")
print(f"  Total images: {total_images}")
print(f"  Train set: {len(train_paths)} images (70%)")
print(f"  Val set: {len(val_paths)} images (15%)")
print(f"  Test set: {len(test_paths)} images (15%)")
print(f"  Number of classes: {len(CLASS_NAMES)}")
print(f"  Batch size: {BATCH_SIZE}")

print("\n🔧 CONFIGURATIONS:")
print(f"  Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"  Normalization: ImageNet")
print(f"  Train augmentations: Flip, Rotation, ColorJitter, Affine")
print(f"  Random seed: 42 (reproducibility)")

print("\n📁 OUTPUT FILES:")
print(f"  ✓ 01_sample_images.png")
print(f"  ✓ 02_class_distribution.png")
print(f"  ✓ phase1_data.pkl (saved data structures)")

print("\n" + "=" * 60)
print("Ready for Phase 2: VGG Model Development")
print("=" * 60)
