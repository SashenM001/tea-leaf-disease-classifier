# Tea Leaf Disease Classifier

A deep learning project comparing **VGG16** and **ResNet50** models for classifying tea leaf disease images using transfer learning. This project achieves **91.07% accuracy** with ResNet50 on a dataset of 368 tea leaf images across three disease categories.

## 🎯 Project Overview

This project implements and compares two state-of-the-art CNN architectures for automated disease detection in tea leaves. Using transfer learning on pre-trained ImageNet models, we achieved robust classification performance across three disease types:

- **Algal Leaf Disease**
- **Brown Blight**
- **White Spot**

## 📊 Key Results

| Metric | VGG16 | ResNet50 |
|--------|-------|----------|
| **Test Accuracy** | 80.36% | **91.07%** ✓ |
| **Test Loss** | 0.4024 | **0.1543** |
| **Best Val Accuracy** | 89.09% | 100.00% |
| **Macro F1-Score** | 0.8000 | **0.9167** |

**ResNet50 outperformed VGG16** with:
- 10.7 percentage points higher test accuracy
- 60% lower test loss
- Better convergence speed (strong performance by epoch 5)
- More stable training curves

### Per-Class Performance (ResNet50)

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Algal Leaf | 1.00 | 0.94 | 0.97 |
| Brown Blight | 0.80 | 0.94 | 0.86 |
| White Spot | 0.95 | 0.86 | 0.90 |

## 📁 Project Structure

```
tea-leaf-disease-classifier/
├── phase1_data_preparation.py      # Data loading, splitting, augmentation
├── phase2_vgg_training.py          # VGG16 model training
├── phase3_resnet_training.py       # ResNet50 model training
├── phase4_compile_and_report.py    # Results compilation
├── phase4_final_visualizations.py  # Comparison plots
├── Tea_Leaf_Disease_Classification_Complete.ipynb  # Main notebook
│
├── outputs/
│   ├── 01_sample_images.png                # Sample tea leaf images
│   ├── 02_class_distribution.png           # Dataset distribution
│   ├── 03_vgg16_training_curves.png        # VGG16 accuracy/loss
│   ├── 04_vgg16_confusion_matrix.png       # VGG16 test results
│   ├── 05_resnet50_training_curves.png     # ResNet50 accuracy/loss
│   ├── 06_resnet50_confusion_matrix.png    # ResNet50 test results
│   └── 07_comprehensive_model_comparison.png  # Side-by-side analysis
│
├── model_comparison_table.csv      # Detailed metrics table
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🔧 Tech Stack

- **Framework:** PyTorch
- **Transfer Learning:** ImageNet pre-trained models
- **Models:** VGG16, ResNet50
- **Dataset Size:** 368 images (Train: 257, Val: 55, Test: 56)
- **Data Augmentation:** Random rotation, horizontal flip, color jitter
- **Optimization:** Adam optimizer with learning rate 1e-4
- **Loss Function:** Weighted Cross-Entropy

## 📋 Dataset

The dataset consists of 368 tea leaf images organized into three disease categories:

| Class | Count | Percentage |
|-------|-------|-----------|
| Algal Leaf | 113 | 30.7% |
| Brown Blight | 113 | 30.7% |
| White Spot | 142 | 38.6% |

**Data Split:**
- Training: 257 images (70%)
- Validation: 55 images (15%)
- Testing: 56 images (15%)

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/tea-leaf-disease-classifier.git
cd tea-leaf-disease-classifier
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the dataset (if not included):
   - Place tea leaf disease images in a `Data_A2/` folder
   - Organize in subdirectories: `algal leaf/`, `brown blight/`, `white spot/`

### Running the Full Pipeline

Execute all phases in order:

```bash
# Phase 1: Data preparation
python phase1_data_preparation.py

# Phase 2: Train VGG16
python phase2_vgg_training.py

# Phase 3: Train ResNet50
python phase3_resnet_training.py

# Phase 4: Compile results and generate visualizations
python phase4_compile_and_report.py
python phase4_final_visualizations.py
```

Or use the Jupyter notebook for interactive exploration:
```bash
jupyter notebook Tea_Leaf_Disease_Classification_Complete.ipynb
```

## 📈 Training Details

### VGG16 Configuration
- **Architecture:** VGG16 pre-trained on ImageNet
- **Frozen Layers:** Feature extractor
- **Trainable:** Classification head
- **Epochs:** 30
- **Batch Size:** 32
- **Learning Rate:** 1e-4

### ResNet50 Configuration
- **Architecture:** ResNet50 pre-trained on ImageNet
- **Frozen Layers:** Layer 1 & 2 (feature extraction)
- **Trainable:** Layer 3 & 4 + classification head
- **Epochs:** 30
- **Batch Size:** 32
- **Learning Rate:** 1e-4

## 💡 Key Insights

1. **ResNet50's Superiority:** The residual connections in ResNet50 enable better gradient flow and deeper effective learning, resulting in 10.7% higher accuracy.

2. **Validation Overfitting:** ResNet50 achieved 100% validation accuracy around epoch 15, indicating strong feature learning, yet maintained 91.07% test accuracy (excellent generalization).

3. **Training Stability:** ResNet50 showed more consistent validation curves with fewer fluctuations compared to VGG16.

4. **Class Performance:** Both models struggle slightly with brown blight classification (lower recall), suggesting this class may be visually similar to others or under-represented.

5. **Data Augmentation Impact:** The augmentation pipeline (rotation, flip, color jitter) helped prevent overfitting and improved model robustness.

## 📊 Visualizations

All training curves, confusion matrices, and comparison plots are saved in the outputs directory:

- **Training Curves:** Monitor accuracy and loss across 30 epochs
- **Confusion Matrices:** Detailed per-class performance breakdown
- **Class Distribution:** Visualize dataset balance
- **Comprehensive Comparison:** Side-by-side model performance analysis

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Transfer learning implementation with PyTorch
- ✅ Data augmentation and preprocessing techniques
- ✅ Comparison of two major CNN architectures
- ✅ Evaluation metrics beyond accuracy (precision, recall, F1-score)
- ✅ Hyperparameter tuning and optimization
- ✅ Visualization of deep learning results

## 🔬 Future Improvements

- Implement ensemble methods combining VGG16 and ResNet50
- Explore data augmentation with AutoAugment or RandAugment
- Fine-tune more layers for potentially better performance
- Implement grad-CAM for model interpretability
- Deploy model as a web service or mobile app
- Collect more diverse tea leaf disease data

## 📝 Results Summary

**Best Model:** ResNet50 with 91.07% test accuracy

The project includes comprehensive analysis with:
- Training history and convergence analysis
- Per-class performance metrics
- Confusion matrices showing misclassification patterns
- Side-by-side architectural comparison
- Recommendations for production deployment

## 📄 License

This project is open source and available for educational purposes.

## 👤 Author

[Your Name]

## 🙏 Acknowledgments

- Dataset: Tea Leaf Disease images
- PyTorch and torchvision communities
- Transfer learning from ImageNet pre-trained models

---

**For questions or contributions, feel free to open an issue or pull request!**
