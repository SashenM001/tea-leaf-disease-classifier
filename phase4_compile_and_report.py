#!/usr/bin/env python3
"""
Phase 4: Compile results, generate comparison plots, and create 2-page PDF report
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_PATH = Path('/Users/sashend/Desktop/NN Assignment 2')

# Load metrics
with open(OUTPUT_PATH / 'vgg16_metrics.pkl','rb') as f:
    vgg = pickle.load(f)
with open(OUTPUT_PATH / 'resnet50_metrics.pkl','rb') as f:
    resnet = pickle.load(f)

# Prepare comparison table
def summarize(metrics):
    return {
        'model': metrics.get('model_name',''),
        'test_accuracy': float(metrics.get('test_accuracy', np.nan)),
        'test_loss': float(metrics.get('test_loss', np.nan)),
        'best_val_accuracy': float(metrics.get('best_val_accuracy', np.nan)),
        'precision_macro': float(np.mean(metrics.get('precision'))),
        'recall_macro': float(np.mean(metrics.get('recall'))),
        'f1_macro': float(np.mean(metrics.get('f1')))
    }

s_vgg = summarize(vgg)
s_resnet = summarize(resnet)

df = pd.DataFrame([s_vgg, s_resnet])
df = df.set_index('model')

# Save comparison CSV
df.to_csv(OUTPUT_PATH / 'model_comparison_table.csv')

# Plotting utilities
def plot_history(ax_acc, ax_loss, hist_vgg, hist_resnet):
    epochs_v = range(1, len(hist_vgg['train_acc'])+1)
    epochs_r = range(1, len(hist_resnet['train_acc'])+1)

    ax_acc.plot(epochs_v, hist_vgg['train_acc'], label='VGG Train', color='tab:blue')
    ax_acc.plot(epochs_v, hist_vgg['val_acc'], label='VGG Val', color='tab:cyan', linestyle='--')
    ax_acc.plot(epochs_r, hist_resnet['train_acc'], label='ResNet Train', color='tab:orange')
    ax_acc.plot(epochs_r, hist_resnet['val_acc'], label='ResNet Val', color='tab:red', linestyle='--')
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy (%)')
    ax_acc.legend()
    ax_acc.grid(alpha=0.2)

    ax_loss.plot(epochs_v, hist_vgg['train_loss'], label='VGG Train', color='tab:blue')
    ax_loss.plot(epochs_v, hist_vgg['val_loss'], label='VGG Val', color='tab:cyan', linestyle='--')
    ax_loss.plot(epochs_r, hist_resnet['train_loss'], label='ResNet Train', color='tab:orange')
    ax_loss.plot(epochs_r, hist_resnet['val_loss'], label='ResNet Val', color='tab:red', linestyle='--')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.legend()
    ax_loss.grid(alpha=0.2)

# Create PDF report (2 pages)
pdf_path = OUTPUT_PATH / 'model_comparison_report.pdf'
with PdfPages(pdf_path) as pdf:
    # Page 1: Title + comparison table + accuracy curves
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.suptitle('Tea Leaf Disease Classification - Model Comparison', fontsize=14, fontweight='bold')

    # Table
    ax_table = fig.add_axes([0.05, 0.62, 0.9, 0.32])
    ax_table.axis('off')
    table_data = df.round(4)
    table = ax_table.table(cellText=table_data.reset_index().values,
                            colLabels=['Model'] + list(table_data.columns),
                            loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.2)

    # Accuracy plot
    ax_acc = fig.add_axes([0.06, 0.33, 0.44, 0.24])
    ax_loss = fig.add_axes([0.53, 0.33, 0.44, 0.24])
    plot_history(ax_acc, ax_loss, vgg['history'], resnet['history'])

    # Short notes
    ax_notes = fig.add_axes([0.05, 0.05, 0.9, 0.22])
    ax_notes.axis('off')
    notes = (
        f"Dataset: 3 classes ({sum(vgg['labels']==0)}+{sum(vgg['labels']==1)}+{sum(vgg['labels']==2)} = {len(vgg['labels'])} samples)\n"
        f"Evaluation: Test set used for final metrics.\n"
        f"VGG16 Test Acc: {s_vgg['test_accuracy']:.2f}%, ResNet50 Test Acc: {s_resnet['test_accuracy']:.2f}%\n"
        "Observations: Compare accuracy, loss curves, and confusion matrices on page 2."
    )
    ax_notes.text(0,0.95,notes, fontsize=10, va='top')

    pdf.savefig(fig)
    plt.close(fig)

    # Page 2: Loss curves + confusion matrices
    fig2 = plt.figure(figsize=(8.27, 11.69))
    fig2.suptitle('Training Loss & Confusion Matrices', fontsize=14, fontweight='bold')

    # Loss and accuracy combined larger
    ax1 = fig2.add_axes([0.06, 0.53, 0.88, 0.4])
    plot_history(ax1, ax1, vgg['history'], resnet['history'])

    # Confusion matrices
    cm_v = vgg['confusion_matrix']
    cm_r = resnet['confusion_matrix']

    ax_cm1 = fig2.add_axes([0.06, 0.08, 0.42, 0.35])
    im1 = ax_cm1.imshow(cm_v, cmap='Blues')
    ax_cm1.set_title('VGG16 Confusion Matrix (Test)')
    ax_cm1.set_xticks(range(len(vgg['class_names']))); ax_cm1.set_yticks(range(len(vgg['class_names'])))
    ax_cm1.set_xticklabels(vgg['class_names'], rotation=45); ax_cm1.set_yticklabels(vgg['class_names'])
    for i in range(len(cm_v)):
        for j in range(len(cm_v)):
            ax_cm1.text(j,i,cm_v[i,j],ha='center',va='center',color='black')

    ax_cm2 = fig2.add_axes([0.52, 0.08, 0.42, 0.35])
    im2 = ax_cm2.imshow(cm_r, cmap='Blues')
    ax_cm2.set_title('ResNet50 Confusion Matrix (Test)')
    ax_cm2.set_xticks(range(len(resnet['class_names']))); ax_cm2.set_yticks(range(len(resnet['class_names'])))
    ax_cm2.set_xticklabels(resnet['class_names'], rotation=45); ax_cm2.set_yticklabels(resnet['class_names'])
    for i in range(len(cm_r)):
        for j in range(len(cm_r)):
            ax_cm2.text(j,i,cm_r[i,j],ha='center',va='center',color='black')

    pdf.savefig(fig2)
    plt.close(fig2)

print(f"PDF report saved to: {pdf_path}")
print(f"Comparison table saved to: {OUTPUT_PATH / 'model_comparison_table.csv'}")
print('Phase 4 complete.')
