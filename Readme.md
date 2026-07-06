# CNN Image Classifier (CIFAR-10)

A Convolutional Neural Network built with TensorFlow/Keras that classifies images into 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Architecture

- 3 convolutional blocks (32 → 64 → 128 filters), each with BatchNorm, MaxPooling, and Dropout
- Fully connected head with Dropout for regularization
- Softmax output over 10 classes

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python cnn_image_classifier.py
```

This downloads the CIFAR-10 dataset automatically, trains for 15 epochs, prints test accuracy, saves the model as `cnn_cifar10_model.keras`, and saves accuracy/loss curves as `training_history.png`.

## Predict on a new image

```bash
python predict.py path/to/image.jpg
```

## Results

Typical test accuracy after 15 epochs: ~78-82%. Increase epochs or add data augmentation for higher accuracy.

## Tech stack

Python, TensorFlow/Keras, NumPy, Matplotlib