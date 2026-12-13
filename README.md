# Avengers Face Classification Using ResNet50 Transfer Learning

## Project Overview

This project uses **Transfer Learning with ResNet50** to classify images of five Avengers actors. A pretrained ResNet50 model is adapted for a five-class image classification task using PyTorch and Torchvision.

The model predicts which of the following actors appears in an input image:

- Chris Evans
- Chris Hemsworth
- Mark Ruffalo
- Robert Downey Jr.
- Scarlett Johansson

## Classes

The class names are taken from the dataset directory structure:

```python
[
    'chris_evans',
    'chris_hemsworth',
    'mark_ruffalo',
    'robert_downey_jr',
    'scarlett_johansson'
]
```

## Technologies and Libraries

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Pillow (PIL)
- Google Colab

## Model Architecture

The project uses a pretrained **ResNet50** model.

The pretrained model parameters are frozen, and the final fully connected layer is replaced with a custom classification head:

```python
nn.Sequential(
    nn.Linear(2048, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(inplace=True),
    nn.Linear(128, 5)
)
```

This classification head maps the ResNet50 features to five output classes.

## Dataset and Preprocessing

The notebook loads the Avengers dataset from a ZIP archive and uses separate training and validation folders with `torchvision.datasets.ImageFolder`.

Images are resized to **224 × 224** pixels and normalized using ImageNet statistics:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

Training-time augmentation includes:

- Random affine transformation (shear and scale)
- Random horizontal flip

Validation images are resized and normalized without random augmentation.

## Training Configuration

| Setting | Value |
|---|---|
| Pretrained architecture | ResNet50 |
| Number of classes | 5 |
| Input image size | 224 × 224 |
| Batch size | 16 |
| Number of epochs | 5 |
| Loss function | Cross-Entropy Loss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Learning-rate scheduler | StepLR (`step_size=4`, `gamma=0.1`) |
| Trainable parameters | Custom final classification head |

The notebook selects CUDA when available and otherwise runs on CPU.

## Model Evaluation

The notebook evaluates the model on a separate validation dataset after each training epoch and reports:

- Validation loss
- Validation accuracy

The validation accuracy observed in the project run was **98.33%**.

This is the result on the validation dataset used in this experiment. Performance on completely new images may differ.

## Predicting New Images

The trained model can also be used to classify images that are uploaded separately from the training and validation datasets.

The prediction workflow:

1. Upload one or more images.
2. Convert each image to RGB.
3. Apply the validation preprocessing transformations.
4. Pass the image through the trained ResNet50 model.
5. Apply softmax to obtain class probabilities.
6. Display the predicted actor and confidence score.

**Note:** The model always chooses one of its five trained classes. It is not currently designed to identify people outside these five classes, so predictions for unknown people may be unreliable.

## How to Run

### Google Colab

1. Open `Avengers_Transfer_Learning.ipynb` in Google Colab.
2. Make the Avengers dataset ZIP file available at the path expected by the notebook, or update the dataset path in the notebook.
3. Run the notebook cells in order.
4. Train the model.
5. Upload new images in the prediction section to test the model.

### Run Locally

Clone the repository:

```bash
git clone https://github.com/venkat-reddy-02/Transfer-Learning-Deep-Learning-.git
cd Transfer-Learning-Deep-Learning-
```

Install the main dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn pillow jupyter
```

Open the notebook:

```bash
jupyter notebook
```

Then open `Avengers_Transfer_Learning.ipynb` and update the dataset paths to match your local setup.

## Future Improvements

- Evaluate the model on a larger, independent test dataset.
- Add a confusion matrix and per-class precision, recall, and F1-score.
- Test robustness with images from different lighting conditions, angles, and backgrounds.
- Add an unknown-person detection or rejection mechanism.
- Save the trained model weights and build a simple prediction interface.

## Author

**Venkata Rao Reddy**

GitHub: [venkat-reddy-02](https://github.com/venkat-reddy-02)

---

This project was developed as part of my learning in Deep Learning, Computer Vision, and Transfer Learning.
