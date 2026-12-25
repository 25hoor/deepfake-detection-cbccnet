# Detecting GAN-generated face images with a six-channel CNN

Code for my MS thesis at the Virtual University of Pakistan:
*Detecting Deception: Convolutional Neural Network-Powered Machine Learning for Deepfake Image Analysis*.

The model separates real face photographs (FFHQ) from fake faces generated with StyleGAN2.

## Method

- **Input:** six-channel images of size 256 x 256: R, G, B and the cross-band channels RG, RB and GB, following the cross-band co-occurrence approach of Barni et al. (2020).
- **Network:** a convolutional neural network (`net_v2.py`, `GAN_net`) with six convolution layers, three max-pooling layers and two dense layers with dropout (30,189,698 parameters). See `results/model_summary.png`.
- **First layer:** the first convolution layer (`convRes`) is constrained after every training step (`constrain_net_weights`), so that it learns residual, high-pass features rather than image content. This follows the constrained convolutional layer of Bayar and Stamm (2018).
- **Training:** TensorFlow/Keras, batch size 64, binary cross-entropy loss, SGD with momentum.

## Data

The data is **not included** in this repository because of its size. The notebook downloads it from Mendeley Data:

Nowroozi, E. (2020). *GAN-Generated Face Features Dataset based on Cross-Band Co-occurrences* (Version 1). Mendeley Data. https://doi.org/10.17632/xt866zxsbc.1

The dataset contains real faces (FFHQ) and StyleGAN2 faces as six-channel co-occurrence features. From it, 6,000 images per class are selected at random for training. Please see the dataset page for its licence.

## Results

Test set: 400 real and 400 StyleGAN2 images, decision threshold 0.5.

| Metric | Value |
| --- | --- |
| Accuracy | 97.62% |
| Precision (GAN class) | 99.22% |
| Recall (GAN class) | 96.00% |
| F1-score (GAN class) | 97.59% |
| ROC-AUC | 0.9994 |
| Average precision | 0.9994 |

Confusion matrix: 397 true negatives, 3 false positives, 16 false negatives and 384 true positives. The model rarely marks a real image as fake, but it misses about 4% of the fake images.

| Confusion matrix | ROC curve |
| --- | --- |
| ![Confusion matrix](results/confusion_matrix.png) | ![ROC curve](results/roc_curve.png) |

| Precision-recall curve | Prediction probabilities |
| --- | --- |
| ![Precision-recall curve](results/pr_curve.png) | ![Distribution of prediction probabilities](results/probability_distribution.png) |

More figures in `results/`: precision and recall against the decision threshold, a box plot of the prediction probabilities, and the full classification report.

**Limits:** the model was trained and tested on one generator (StyleGAN2) only, and it was not tested on compressed or attacked images.

## How to run

1. Open `GanDetection_6co.ipynb` in Google Colab (a GPU runtime is recommended).
2. Upload `net_v2.py` to the Colab session.
3. Run the cells in order. The first cells download and unzip the dataset.

### Using the trained model

The trained model (`6_co_0_99.keras.zip`) is attached to this repository's **Releases** page. Unzip it, then load it:

```python
import os, json, keras

EXTRACTED_DIR = "model_dir"  # folder with config.json and model.weights.h5

with open(os.path.join(EXTRACTED_DIR, "config.json")) as f:
    config_json = json.load(f)
model = keras.Sequential.from_config(config_json["config"])
model.load_weights(os.path.join(EXTRACTED_DIR, "model.weights.h5"))
```

## Requirements

See `requirements.txt` (Python 3, TensorFlow 2, Keras, NumPy, h5py).

## Publication

Rasheed, H., Munawar, S., & Naveed, N. "Detecting Deception: Convolutional Neural Network-Powered Machine Learning for Deepfake Image Analysis." IEEE IT Professional, minor revision submitted, 2026.

Supervisors: Dr Nasir Naveed and Dr Saima Munawar, Virtual University of Pakistan.

## References

- Barni, M., Kallas, K., Nowroozi, E., & Tondi, B. (2020). CNN detection of GAN-generated face images based on cross-band co-occurrences analysis. *IEEE International Workshop on Information Forensics and Security (WIFS)*.
- Bayar, B., & Stamm, M. C. (2018). Constrained convolutional neural networks: A new approach towards general purpose image manipulation detection. *IEEE Transactions on Information Forensics and Security*, 13(11), 2691–2706.
- Karras, T., Laine, S., Aittala, M., Hellsten, J., Lehtinen, J., & Aila, T. (2020). Analyzing and improving the image quality of StyleGAN. *CVPR*.
- Nowroozi, E. (2020). GAN-Generated Face Features Dataset based on Cross-Band Co-occurrences. Mendeley Data, V1. doi:10.17632/xt866zxsbc.1
