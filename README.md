# Mini Neural Network — Breast Cancer Classification

A binary classification project built with **PyTorch** to predict whether a tumour is malignant or benign using the Breast Cancer Wisconsin Diagnostic dataset.

This project explores the fundamentals of neural network development, including data preprocessing, model training, backpropagation, optimization, and evaluation.

## 🎯 Project Objective

Build and train a neural network that classifies tumours into two categories:

- **Malignant (0)**
- **Benign (1)**

The objective is to understand the complete machine-learning workflow, from loading a dataset to evaluating a trained neural network.

## 🛠️ Technologies Used

- **Python** — Programming language
- **PyTorch** — Neural network development and training
- **Scikit-learn** — Dataset loading, data splitting and feature scaling
- **Matplotlib** — Training loss visualization

## 📊 Dataset

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset provided by Scikit-learn.

| Property | Value |
|---|---|
| Total samples | 569 |
| Input features | 30 |
| Output classes | 2 |
| Training split | 80% |
| Testing split | 20% |

Each sample contains 30 numerical measurements describing characteristics of a tumour.

## 🧠 Neural Network Architecture

The network uses a fully connected feedforward architecture:

**30 → 16 → 8 → 2**

- Input layer: 30 features
- Hidden layer 1: 16 neurons with ReLU
- Hidden layer 2: 8 neurons with ReLU
- Output layer: 2 class scores

## ⚙️ Key Concepts Implemented

- Dataset loading and exploration
- Training and testing data splitting
- Stratified sampling
- Feature standardization
- PyTorch tensors
- TensorDataset and DataLoader
- Fully connected neural networks
- Forward propagation
- CrossEntropyLoss
- Adam optimizer
- Backpropagation and gradient calculation
- Batch-based training
- Epochs and loss tracking
- Model evaluation
- Classification accuracy
- Prediction comparison
- Training loss visualization

## 🔄 Machine Learning Workflow

1. Load and inspect the dataset.
2. Split the dataset into training and testing sets.
3. Standardize numerical features using training-set statistics.
4. Convert the data into PyTorch tensors.
5. Prepare batches using DataLoader.
6. Build the neural network.
7. Train the network using CrossEntropyLoss and Adam.
8. Evaluate the trained model on unseen test data.
9. Display sample predictions.
10. Visualize the training loss across epochs.

## 📈 Results

The model is evaluated using classification accuracy on the held-out test dataset.

A training loss graph is also generated to observe how the model's loss changes across epochs.

## ▶️ How to Run

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd Project-6-Mini-Neural-Network
```

**3. Install dependencies**

```bash
pip install torch scikit-learn matplotlib
```

**4. Run the project**

```bash
python main.py
```

## ⚠️ Disclaimer

This project is intended for educational purposes only. It is not a clinically validated medical diagnostic system and must not be used to make medical decisions.

## 🎓 Learning Outcome

This project was developed as part of a Python and AI learning roadmap, focusing on understanding the fundamentals of neural networks and practical model training using PyTorch.