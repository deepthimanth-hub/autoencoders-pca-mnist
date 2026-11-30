# Autoencoders for Dimension Reduction and Classification

**CS601T: Deep Learning | Programming Assignment IV | Group 29 | Autumn 2026**

A study of whether learned compressed representations help classification. A five-class subset of MNIST (digits 1, 3, 6, 7, 9) is compressed to 32, 64, 128 and 256 dimensions using **PCA**, **1-hidden-layer autoencoders**, and **3-hidden-layer autoencoders**, plus two **denoising autoencoders** (20% and 40% noise). Every representation is classified by the same family of fully connected neural networks (FCNN), and the best result is compared with the raw-pixel FCNN from Assignment 3. In total, 10 autoencoders and 62 FCNN classifiers were trained. Implemented in PyTorch, NumPy and scikit-learn.

## Team

| Name | Roll Number |
|------|-------------|
| Deepthimanth | MC23BT008 |
| Sujith | CS23BT023 |
| Dayakar | CS23BT047 |

## Repository Structure

```
.
├── Group29_Assignment4_code/
│   ├── config.py                  # Paths, seeds, FCNN architectures, training budgets, noise settings
│   ├── data.py                    # Loads Group_29 images, flattens to 784-d, scales to [0,1], caches as npz
│   ├── utils.py                   # Seeding, output folders, JSON I/O, confusion-matrix plots
│   ├── models.py                  # Autoencoder (1 / 3 hidden layers), denoising corruption, training, encode/reconstruct
│   ├── fcnn.py                    # FCNN classifier + architecture search (shared by Tasks 1, 3, 4, 5)
│   ├── task1_pca.py               # Task 1: PCA (32/64/128/256) + FCNN classification
│   ├── task2_autoencoders.py      # Task 2: train 8 autoencoders, reconstruction errors and images
│   ├── task3_classify_ae1.py      # Task 3: classify 1-hidden autoencoder codes
│   ├── task4_classify_ae3.py      # Task 4: classify 3-hidden autoencoder codes
│   ├── task5_denoising.py         # Task 5: denoising autoencoders (20% and 40% noise)
│   ├── task6_weights.py           # Task 6: weight visualization
│   └── run_all.py                 # Runs the whole pipeline in order
├── Group_29/
│   ├── train/{1,3,6,7,9}/         # 2,277 images per class
│   ├── val/{1,3,6,7,9}/           # 759 images per class
│   └── test/{1,3,6,7,9}/          # 759 images per class
├── outputs/                       # Results (JSON), figures, saved models (created when scripts run)
├── Group29_Assignment4_report.pdf
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- scikit-learn
- Matplotlib
- Pillow

```bash
pip install torch numpy scikit-learn matplotlib pillow
```

## How to Run

Point the scripts at the dataset and choose an output folder, then run the tasks in order:

```bash
export DATA_DIR=/path/to/Group_29     # folder containing train/ val/ test/
export OUT_DIR=outputs                # results, figures, saved models

python data.py                        # sanity check of the data
python task1_pca.py
python task2_autoencoders.py          # trains 8 autoencoders and saves the models
python task3_classify_ae1.py
python task4_classify_ae3.py
python task5_denoising.py             # needs Task 3 results
python task6_weights.py               # needs Tasks 3 and 5

# Or run everything
python run_all.py

# Quick smoke test (tiny training budget, only checks that the code works)
QUICK=1 python run_all.py
```

Results (JSON) and figures are written to `OUT_DIR/task1 ... task6`. Tunable settings (architectures, epochs, noise level, sigmoid/tanh) are in `config.py`.

## Experimental Setup

| Setting | Value |
|---------|-------|
| Dataset | 5-class MNIST subset (digits 1, 3, 6, 7, 9), 28x28 flattened to 784-d, scaled to [0, 1] |
| Split (provided) | 11,385 train / 3,795 val / 3,795 test (60/20/20, balanced per class) |
| PCA | Eigenvectors and mean from the training set only; 32, 64, 128, 256 components |
| Autoencoders | 1-hidden: 784-b-784; 3-hidden: 784-400-b-400-784; b = 32, 64, 128, 256 |
| AE activations | Logistic sigmoid in hidden layers, linear bottleneck, linear output |
| AE training | MSE loss, Adam (lr 0.001), batch 128, max 150 epochs, early stopping (patience 15) |
| Denoising AE | 1 hidden layer, bottleneck 128; each pixel gets N(0,1) noise with probability q = 0.2 or 0.4 |
| FCNN classifier | ReLU hidden layers, Kaiming init, softmax output, cross-entropy |
| FCNN training | Adam (lr 0.001), batch 128, max 100 epochs, early stopping on validation loss (patience 10) |
| Feature scaling for FCNN | Standardised with training-set mean and std |
| Random seed | 42 |

FCNN architectures (same five for Tasks 1, 3, 4; Task 5 reuses the best of Task 3):

| Name | Hidden layers |
|------|---------------|
| FCNN-1 | [128] |
| FCNN-2 | [256] |
| FCNN-3 | [256, 128] |
| FCNN-4 | [512, 256] |
| FCNN-5 | [512, 256, 128] |

## Results

### Reconstruction error (test data, mean squared error per pixel)

| Bottleneck | 1-hidden AE | 3-hidden AE |
|-----------|-------------|-------------|
| 32 | 0.01386 | 0.00677 |
| 64 | 0.00772 | 0.00449 |
| 128 | 0.00378 | 0.00285 |
| 256 | 0.00132 | 0.00215 |

Denoising autoencoders (bottleneck 128, error on clean test images): vanilla 0.00378, 20% noise 0.01018, 40% noise 0.01419.

### Classification (best FCNN per representation, selected on validation accuracy)

| Method | Representation | Best FCNN | Val Accuracy | Test Accuracy | Test Errors |
|--------|----------------|-----------|--------------|---------------|-------------|
| Assignment 3 (best) | 784 raw pixels | 784-48-32-16-8-5 (Adam) | 98.68% | 98.23% | 67 / 3795 |
| Task 1: PCA | 64 dims | [256] | 98.79% | 98.52% | 56 / 3795 |
| Task 3: 1-hidden AE | 128 dims | [256] | 98.63% | 98.63% | 52 / 3795 |
| Task 4: 3-hidden AE | 256 dims | [256] | 98.79% | 98.58% | 54 / 3795 |
| Task 5: denoising AE, 20% noise | 128 dims | [256] | 98.92% | **98.71%** | 49 / 3795 |
| Task 5: denoising AE, 40% noise | 128 dims | [256] | 98.87% | 98.63% | 52 / 3795 |

Test accuracy by reduced dimension (best FCNN for each):

| Dimension | PCA | 1-hidden AE | 3-hidden AE |
|-----------|-----|-------------|-------------|
| 32 | 98.50% | 98.55% | 98.42% |
| 64 | 98.52% | 98.58% | 98.39% |
| 128 | 98.00% | 98.63% | 98.52% |
| 256 | 96.84% | 98.21% | 98.58% |

### Best configuration (selected on validation accuracy over all 14 representations)

| Metric | Value |
|--------|-------|
| Representation | Denoising AE (20% noise), bottleneck 128 |
| Classifier | FCNN [256] (ReLU, Adam, batch 128) |
| Validation accuracy | 98.92% |
| Test accuracy | 98.71% |
| Test errors | 49 / 3795 |

Test confusion matrix (rows = true, columns = predicted):

| True \ Pred | 1 | 3 | 6 | 7 | 9 |
|-------------|-----|-----|-----|-----|-----|
| 1 | 751 | 3 | 2 | 3 | 0 |
| 3 | 1 | 750 | 3 | 3 | 2 |
| 6 | 0 | 2 | 757 | 0 | 0 |
| 7 | 2 | 3 | 2 | 746 | 6 |
| 9 | 2 | 4 | 0 | 11 | 742 |

The report includes all validation tables for every architecture, confusion matrices for every representation, reconstructed images, weight visualizations and the class-wise metrics. See the [report](Group29_Assignment4_report.pdf).

## Key Observations

- **PCA:** best at 64 dimensions (98.52%), almost tied with 32. Accuracy drops at 128 (98.00%) and 256 (96.84%) even though more variance is retained, as the low-variance components mostly carry noise and get amplified by standardisation.
- **Reconstruction:** error falls as the bottleneck grows. The 3-hidden (nonlinear) autoencoder reconstructs better at small bottlenecks (32, 64, 128), while the 1-hidden (linear) autoencoder wins at 256, where the 3-hidden models stopped at the 150-epoch limit.
- **Reconstruction vs. classification:** better reconstruction does not give better classification. The 3-hidden codes are no better than the 1-hidden codes (98.58% vs. 98.63%), since autoencoders are trained without labels.
- **Stability:** autoencoder codes stay in a narrow accuracy range across code sizes, while PCA degrades at large sizes.
- **Denoising:** higher reconstruction error on clean images, but slightly better classification at 20% noise (98.71%), suggesting a mild regularisation effect.
- **Weight visualization:** filters of the vanilla autoencoder look speckled and high-frequency, while denoising autoencoder filters are smoother with stroke-like and loop-like patches.
- **Versus Assignment 3:** every best result beats the raw-pixel FCNN (98.23%, 67 errors); the best model makes 18 fewer errors. This comparison is indicative only, as the two assignments use different training pipelines.
- **Error structure:** the main confusion is 9 ↔ 7, the same pair as in Assignment 3.
- **Limitations:** each model was trained once (one seed), and differences between the best methods are only a few test images (one image = 0.026%).

## Acknowledgements

Course: CS601T Deep Learning, Autumn 2026 (Programming Assignment IV).
### Output Files (plots, saved models, JSON results)

All generated outputs (figures, saved autoencoder models, and result JSON files for Tasks 1 to 6) are available on Google Drive:

**[Assignment 4 Results (Google Drive)](https://drive.google.com/drive/folders/1GthXqt-ONQx7w9UYpmhY7jE7MoozMv_5?usp=drive_link)**
