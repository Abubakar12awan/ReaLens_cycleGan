# ReaLens_cycleGan

**Professional CycleGAN implementation for LDR → HDR image translation with intelligent exposure selection**

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 **Project Overview**

ReaLens_cycleGan provides a complete pipeline for selecting optimal Low Dynamic Range (LDR) images from multi-exposure scenes and training CycleGAN models for high-quality image-to-image translation tasks. The system intelligently selects the best exposure from multiple candidates using advanced image quality metrics.

### **Key Features**
- 🔍 **Intelligent LDR Selection**: Automated best exposure selection using lightweight image quality metrics
- ⚡ **Complete Training Pipeline**: End-to-end workflow from dataset preparation to inference
- 🎨 **Professional Results**: High-quality LDR → HDR translation using CycleGAN architecture
- 🔧 **Cross-Platform Support**: Compatible with Windows, macOS, and Linux
- 📊 **Reproducible Experiments**: Professional, repeatable instructions for consistent results

---

## 📋 **Table of Contents**

- [Quick Start](#-quick-start)
- [Dataset Preparation](#-dataset-preparation)
- [Training](#-training)
- [Testing & Inference](#-testing--inference)
- [Installation](#-installation)
- [File Structure](#-file-structure)
- [Tips & Troubleshooting](#-tips--troubleshooting)
- [Contributing](#-contributing)

---

## 🚀 **Quick Start**

### **1. Clone Repository**

```bash
# HTTPS (public access)
git clone https://github.com/MLBenchPvtLtd/ReaLens_cycleGan.git

# SSH (recommended for contributors)
git clone git@github.com:MLBenchPvtLtd/ReaLens_cycleGan.git

cd ReaLens_cycleGan
```

### **2. Environment Setup**

Choose your preferred environment management tool:

#### **Option A: Virtual Environment (Recommended)**

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### **Option B: Conda Environment**
```bash
conda env create -f environment.yml -n realens
conda activate realens
```

### **3. Install Dependencies**

```bash
# Install core dependencies
pip install -r requirements.txt

# Install additional packages
pip install dominate visdom scipy numpy pillow opencv-python
```

> **⚠️ Important**: For PyTorch installation with CUDA support, visit [pytorch.org](https://pytorch.org) to get the correct command for your system. For CPU-only installation:
> ```bash
> pip install torch torchvision
> ```

---

## 📁 **Dataset Preparation**

### **Required Dataset Structure**

Your dataset must follow this hierarchical structure:

```
your_dataset_root/
├── scene_1/
│   ├── source/          # Multiple LDR candidate images
│   │   ├── img_0001.jpg
│   │   ├── img_0002.jpg
│   │   └── ...
│   └── output/          # Ground-truth reference image
│       └── target.jpg
├── scene_2/
│   ├── source/
│   └── output/
└── ...
```

### **Step 1: Best LDR Selection**

Select optimal LDR images and create CycleGAN-compatible pairs:

```bash
# Windows example
python best_ldr.py --root D:\ReaLens\jpeg_stage1Just0 --outdir D:\cyclegan_data

# Linux/macOS example
python best_ldr.py --root /home/user/jpeg_stage1Just0 --outdir /home/user/cyclegan_data
```

**Output structure:**
```
cyclegan_data/
├── setA/                    # Selected LDR inputs
├── setB/                    # Corresponding ground-truth outputs
├── paired_selection.csv     # Selection metadata
└── paired_selection.json    # Detailed selection results
```

### **Step 2: Train/Validation/Test Split**

Create proper dataset splits for training:

```bash
python split_cyclegan_dataset.py \
    --input D:\cyclegan_data \
    --output D:\my_final_dataset \
    --ratios 0.8,0.1,0.1
```

**Final dataset structure:**
```
my_final_dataset/
├── trainA/  trainB/     # Training sets (80%)
├── valA/    valB/       # Validation sets (10%)
└── testA/   testB/      # Test sets (10%)
```

---

## 🎓 **Training**

Launch CycleGAN training with optimized parameters:

```bash
python train.py \
    --dataroot D:\my_final_dataset \
    --name realens_experiment \
    --model cycle_gan \
    --load_size 512 \
    --crop_size 512 \
    --batch_size 1 \
    --n_epochs 100 \
    --n_epochs_decay 100 \
    --save_epoch_freq 10
```

### **Training Parameters**

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `--load_size` | Input image resolution | 512-1024 |
| `--crop_size` | Training crop size | Same as load_size |
| `--batch_size` | Batch size (GPU dependent) | 1-4 |
| `--n_epochs` | Training epochs | 100-200 |
| `--n_epochs_decay` | Learning rate decay epochs | Same as n_epochs |
| `--save_epoch_freq` | Model checkpoint frequency | 10-20 |

---

## 🧪 **Testing & Inference**

Generate predictions on test data:

Rememeber one thing, In the checkpoints folder copy this file latest_net_G_A.pth and change then change the copied file name to latest_net_G.pth
```bash
python test.py \
    --dataroot D:\my_final_dataset\testA \
    --name realens_experiment \
    --model test \
    --preprocess scale_width \
    --load_size 728 \
    --results_dir ./full_image_output \
    --no_dropout
```
--name realens_experiment "you can find this name in your checkpoint folder"

**Output files:**
- `real_image`: Original input images
- `fake_img`: Model-generated predictions

---

## 💻 **Installation**

### **System Requirements**
- **Python**: 3.7 or higher
- **GPU**: CUDA-compatible GPU recommended for training
- **Memory**: 8GB+ RAM, 4GB+ VRAM for GPU training
- **Storage**: 10GB+ for datasets and models

### **Core Dependencies**
```
torch>=1.0.0
torchvision
pillow
opencv-python
numpy
scipy
dominate
visdom
```

---

## 📂 **File Structure**

```
ReaLens_cycleGan/
├── best_ldr.py                 # LDR selection algorithm
├── split_cyclegan_dataset.py   # Dataset splitting utility
├── train.py                    # CycleGAN training script
├── test.py                     # Inference script
├── requirements.txt            # Python dependencies
├── environment.yml             # Conda environment file
├── notebooks/                  # Jupyter experiments
├── utilities/                  # Helper functions
└── README.md                   # This file
```

---

## 🛠️ **Tips & Troubleshooting**

### **Performance Optimization**
- **GPU Training**: Ensure CUDA-compatible PyTorch installation for faster training
- **Memory Management**: Reduce `batch_size` if encountering OOM errors
- **Image Resolution**: Start with 512px, increase gradually based on GPU capacity

### **Common Issues**
- **Import Errors**: Verify virtual environment activation and dependency installation
- **CUDA Issues**: Check PyTorch CUDA compatibility with your driver version
- **Dataset Errors**: Ensure proper folder structure and file permissions

### **Best Practices**
- Use **Git LFS** for model checkpoints and large files
- Use **SSH keys** for repository access to avoid repeated authentication
- **Monitor training** with Visdom for real-time loss visualization
- **Regular checkpoints** to prevent training loss

---

## 🔄 **Workflow Summary**

1. **Prepare** → Structure your multi-exposure dataset
2. **Select** → Run `best_ldr.py` for optimal LDR selection  
3. **Split** → Use `split_cyclegan_dataset.py` for train/val/test splits
4. **Train** → Execute `train.py` with appropriate parameters
5. **Test** → Generate results with `test.py`
6. **Evaluate** → Analyze output quality and iterate

---


## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


---

### **Built with ❤️ by MLBench Pvt Ltd**

*For professional computer vision solutions and custom AI development,contact Ml Bench
