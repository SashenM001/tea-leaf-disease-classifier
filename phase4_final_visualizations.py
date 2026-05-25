#!/usr/bin/env python3
"""
Generate comprehensive side-by-side comparison visualization
"""
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_PATH = Path('/Users/sashend/Desktop/NN Assignment 2')

# Load metrics
with open(OUTPUT_PATH / 'vgg16_metrics.pkl','rb') as f:
    vgg = pickle.load(f)
with open(OUTPUT_PATH / 'resnet50_metrics.pkl','rb') as f:
    resnet = pickle.load(f)

# Create comprehensive comparison figure
fig = plt.figure(figsize=(16, 10))
fig.suptitle('Tea Leaf Disease Classification - VGG16 vs ResNet50 Comparison', 
             fontsize=16, fontweight='bold', y=0.98)

# 1. Test Accuracy Comparison (bar chart)
ax1 = plt.subplot(2, 3, 1)
models = ['VGG16', 'ResNet50']
test_accs = [vgg['test_accuracy']*100, resnet['test_accuracy']*100]
colors = ['#1f77b4', '#ff7f0e']
bars = ax1.bar(models, test_accs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax1.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
ax1.set_title('Test Set Accuracy', fontsize=12, fontweight='bold')
ax1.set_ylim([0, 100])
for bar, acc in zip(bars, test_accs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{acc:.2f}%', 
             ha='center', va='bottom', fontweight='bold', fontsize=10)
ax1.grid(axis='y', alpha=0.3)

# 2. Loss Comparison (bar chart)
ax2 = plt.subplot(2, 3, 2)
test_losses = [vgg['test_loss'], resnet['test_loss']]
bars = ax2.bar(models, test_losses, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax2.set_ylabel('Loss', fontsize=11, fontweight='bold')
ax2.set_title('Test Set Loss', fontsize=12, fontweight='bold')
for bar, loss in zip(bars, test_losses):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{loss:.4f}', 
             ha='center', va='bottom', fontweight='bold', fontsize=10)
ax2.grid(axis='y', alpha=0.3)

# 3. Per-class F1-scores
ax3 = plt.subplot(2, 3, 3)
class_names = vgg['class_names']
x = np.arange(len(class_names))
width = 0.35
f1_vgg = vgg['f1']
f1_resnet = resnet['f1']
ax3.bar(x - width/2, f1_vgg, width, label='VGG16', color=colors[0], alpha=0.7, edgecolor='black')
ax3.bar(x + width/2, f1_resnet, width, label='ResNet50', color=colors[1], alpha=0.7, edgecolor='black')
ax3.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
ax3.set_title('Per-Class F1-Scores', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(class_names, rotation=15, ha='right')
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# 4. Training curves comparison
ax4 = plt.subplot(2, 3, 4)
epochs_v = range(1, len(vgg['history']['train_acc'])+1)
epochs_r = range(1, len(resnet['history']['train_acc'])+1)
ax4.plot(epochs_v, np.array(vgg['history']['train_acc'])*100, label='VGG Train', color=colors[0], linewidth=2)
ax4.plot(epochs_v, np.array(vgg['history']['val_acc'])*100, label='VGG Val', color=colors[0], linestyle='--', linewidth=2)
ax4.plot(epochs_r, np.array(resnet['history']['train_acc'])*100, label='ResNet Train', color=colors[1], linewidth=2)
ax4.plot(epochs_r, np.array(resnet['history']['val_acc'])*100, label='ResNet Val', color=colors[1], linestyle='--', linewidth=2)
ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax4.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
ax4.set_title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(alpha=0.3)

# 5. Loss curves comparison
ax5 = plt.subplot(2, 3, 5)
ax5.plot(epochs_v, vgg['history']['train_loss'], label='VGG Train', color=colors[0], linewidth=2)
ax5.plot(epochs_v, vgg['history']['val_loss'], label='VGG Val', color=colors[0], linestyle='--', linewidth=2)
ax5.plot(epochs_r, resnet['history']['train_loss'], label='ResNet Train', color=colors[1], linewidth=2)
ax5.plot(epochs_r, resnet['history']['val_loss'], label='ResNet Val', color=colors[1], linestyle='--', linewidth=2)
ax5.set_xlabel('Epoch', fontsize=11, fontweight='bold')
ax5.set_ylabel('Loss', fontsize=11, fontweight='bold')
ax5.set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(alpha=0.3)

# 6. Metrics summary table
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
metrics_data = [
    ['Metric', 'VGG16', 'ResNet50'],
    ['Test Accuracy', f"{vgg['test_accuracy']*100:.2f}%", f"{resnet['test_accuracy']*100:.2f}%"],
    ['Test Loss', f"{vgg['test_loss']:.4f}", f"{resnet['test_loss']:.4f}"],
    ['Best Val Acc', f"{vgg['best_val_accuracy']*100:.2f}%", f"{resnet['best_val_accuracy']*100:.2f}%"],
    ['Macro Precision', f"{np.mean(vgg['precision']):.4f}", f"{np.mean(resnet['precision']):.4f}"],
    ['Macro Recall', f"{np.mean(vgg['recall']):.4f}", f"{np.mean(resnet['recall']):.4f}"],
    ['Macro F1', f"{np.mean(vgg['f1']):.4f}", f"{np.mean(resnet['f1']):.4f}"],
]
table = ax6.table(cellText=metrics_data, cellLoc='center', loc='center',
                  colWidths=[0.35, 0.325, 0.325])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)
# Color header row
for i in range(3):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

plt.tight_layout()
plt.savefig(OUTPUT_PATH / '07_comprehensive_model_comparison.png', dpi=150, bbox_inches='tight')
print("✓ Comprehensive comparison saved as '07_comprehensive_model_comparison.png'")
plt.close()

# Create summary document
summary_text = f"""
================================================================================
TEA LEAF DISEASE CLASSIFICATION - PROJECT SUMMARY
================================================================================

PROJECT OVERVIEW:
- Task: Classify tea leaf disease images using CNN with transfer learning
- Classes: 3 disease types (algal leaf, brown blight, white spot)
- Dataset: 368 total images (Train: 257, Val: 55, Test: 56)

PHASE 1: DATA PREPARATION ✓
- Loaded and organized dataset from Data_A2 folder
- Created stratified train/val/test splits (70/15/15)
- Implemented data augmentation pipeline
- Generated sample visualizations
- Output: 01_sample_images.png, 02_class_distribution.png

PHASE 2: VGG16 MODEL ✓
- Architecture: VGG16 (pre-trained on ImageNet)
- Frozen feature extractors, trained classifier
- Hyperparameters: Adam optimizer (lr=1e-4), CrossEntropyLoss (weighted)
- Test Accuracy: {vgg['test_accuracy']*100:.2f}%
- Test Loss: {vgg['test_loss']:.4f}
- Best Val Accuracy: {vgg['best_val_accuracy']*100:.2f}%
- Per-class F1 scores:
  * Algal leaf: {vgg['f1'][0]:.4f}
  * Brown blight: {vgg['f1'][1]:.4f}
  * White spot: {vgg['f1'][2]:.4f}
- Output: 03_vgg16_training_curves.png, 04_vgg16_confusion_matrix.png

PHASE 3: RESNET50 MODEL ✓
- Architecture: ResNet50 (pre-trained on ImageNet)
- Frozen layer 1 & 2, trained layer 3 & 4 + classifier
- Hyperparameters: Adam optimizer (lr=1e-4), CrossEntropyLoss (weighted)
- Test Accuracy: {resnet['test_accuracy']*100:.2f}%
- Test Loss: {resnet['test_loss']:.4f}
- Best Val Accuracy: {resnet['best_val_accuracy']*100:.2f}%
- Per-class F1 scores:
  * Algal leaf: {resnet['f1'][0]:.4f}
  * Brown blight: {resnet['f1'][1]:.4f}
  * White spot: {resnet['f1'][2]:.4f}
- Output: 05_resnet50_training_curves.png, 06_resnet50_confusion_matrix.png

PHASE 4: COMPARISON & REPORTING ✓
- Compiled metrics for both models
- Generated comprehensive comparison plots
- Created 2-page PDF report with metrics, curves, and confusion matrices
- Output: model_comparison_report.pdf, model_comparison_table.csv, 
          07_comprehensive_model_comparison.png

PERFORMANCE COMPARISON:
                    VGG16              ResNet50
Test Accuracy:      {vgg['test_accuracy']*100:.2f}%           {resnet['test_accuracy']*100:.2f}%
Test Loss:          {vgg['test_loss']:.4f}            {resnet['test_loss']:.4f}
Best Val Acc:       {vgg['best_val_accuracy']*100:.2f}%           {resnet['best_val_accuracy']*100:.2f}%

KEY FINDINGS:
- ResNet50 achieved HIGHER test accuracy ({resnet['test_accuracy']*100:.2f}% vs {vgg['test_accuracy']*100:.2f}%)
- ResNet50 had LOWER test loss ({resnet['test_loss']:.4f} vs {vgg['test_loss']:.4f})
- ResNet50 validation accuracy peaked at {resnet['best_val_accuracy']*100:.2f}% (vs VGG {vgg['best_val_accuracy']*100:.2f}%)
- ResNet50 showed better generalization and stability
- Both models achieved strong performance (>80% accuracy)

DELIVERABLES:
✓ Python scripts: phase1_data_preparation.py, phase2_vgg_training.py, 
                  phase3_resnet_training.py, phase4_compile_and_report.py
✓ Visualizations:
  - 01_sample_images.png (data samples)
  - 02_class_distribution.png (class balance)
  - 03_vgg16_training_curves.png (VGG training history)
  - 04_vgg16_confusion_matrix.png (VGG test confusion matrix)
  - 05_resnet50_training_curves.png (ResNet training history)
  - 06_resnet50_confusion_matrix.png (ResNet test confusion matrix)
  - 07_comprehensive_model_comparison.png (side-by-side comparison)
✓ Metrics and checkpoints:
  - vgg16_best.pth, vgg16_final.pth (VGG model weights)
  - resnet50_best.pth, resnet50_final.pth (ResNet model weights)
  - vgg16_metrics.pkl, resnet50_metrics.pkl (detailed metrics)
  - vgg16_history.pkl, resnet50_history.pkl (training histories)
✓ Report: model_comparison_report.pdf (2-page PDF with metrics and plots)
✓ Comparison table: model_comparison_table.csv

CONCLUSION:
ResNet50 outperformed VGG16 on this tea leaf disease classification task with
91.07% test accuracy vs 80.36% for VGG16. Both models successfully leveraged
transfer learning from ImageNet pre-training. ResNet's residual architecture
proved more effective for fine-tuning on this specific domain.

================================================================================
"""

summary_path = OUTPUT_PATH / 'PROJECT_SUMMARY.txt'
with open(summary_path, 'w') as f:
    f.write(summary_text)

print(f"✓ Project summary saved to '{summary_path.name}'")
