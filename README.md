# Fashion-MNIST Autoencoder Regularization Study

[cite_start]This repository contains a custom NumPy-based implementation of an autoencoder designed to compress and reconstruct the Fashion-MNIST dataset[cite: 2, 28]. [cite_start]The primary objective of this project is to build and analyze autoencoders while comparing different regularization techniques[cite: 2]. [cite_start]The models are evaluated based on reconstruction quality, generalization to unseen data, and the structural integrity of the learned latent space using UMAP visualizations[cite: 9, 10].

## Dataset

[cite_start]We use the Fashion-MNIST (Zalando) dataset, which consists of grayscale images spanning 10 different clothing categories[cite: 12, 13].
* [cite_start]**Dimensions**: 28x28 pixels, flattened into a 784-dimensional vector[cite: 13, 27].
* [cite_start]**Data Split**: 60,000 images in the training set and 10,000 images in the test set[cite: 16, 17].
* [cite_start]**Preprocessing**: All pixel values are normalized to the [0, 1] range to ensure stable training[cite: 21, 24].

## Model Architecture

[cite_start]The autoencoder is built from scratch in NumPy and shares a common fully-connected structure across all experiments[cite: 31]:
* [cite_start]**Encoder**: Input (784-dimensional vector) $\rightarrow$ Hidden Layer 1 (512 neurons, ReLU) $\rightarrow$ Bottleneck (128 neurons, ReLU)[cite: 36].
* [cite_start]**Latent Space**: The 128-neuron bottleneck serves as the compressed representation (latent code)[cite: 36, 37].
* [cite_start]**Decoder**: Hidden Layer 1 (512 neurons, ReLU) $\rightarrow$ Output Layer (784 neurons, Sigmoid activation to keep outputs in [0,1])[cite: 40, 41].
* [cite_start]**Initialization & Loss**: Weights are initialized using a He/Xavier style initialization to keep activations at a reasonable scale[cite: 42]. [cite_start]The models are optimized using Mean Squared Error (MSE) loss between the input and reconstructed image[cite: 43].

## Regularization Techniques Evaluated
[cite_start]To understand how to best constrain the network, five distinct configurations are trained[cite: 63]:

1.  [cite_start]**Baseline**: No L1/L2, no dropout, no noise[cite: 65].
2.  [cite_start]**L2 Regularization (Weight Decay)**: Adds a penalty proportional to the square of the weights to encourage smaller weights and reduce overfitting (L2 lambda = 0.0001)[cite: 48, 68].
3.  [cite_start]**Dropout**: Randomly drops 30% of activations during training to force the network to not rely heavily on any single neuron[cite: 54, 55, 72].
4.  [cite_start]**Noise + L1 (Sparse Denoising Autoencoder)**: Injects Gaussian noise (factor = 0.2) to make the model robust to perturbations, combined with an L1 penalty (lambda = 0.00005) to encourage sparse weights[cite: 57, 58, 75, 76].
5.  [cite_start]**Combined**: A balanced mix of L2 (0.00005), Dropout (0.2), and Noise (0.15)[cite: 78, 79, 81].

[cite_start]All models share standard hyper-parameters: a batch size of 256, a learning rate of 0.001, and utilize early stopping with a patience of 15 epochs[cite: 84, 85, 86].

## Installation & Usage

### Prerequisites
Make sure you have Python 3.x installed. You will need the following libraries:
`pip install numpy matplotlib tensorflow scikit-learn umap-learn`
*(Note: `tensorflow` is only used to fetch the Fashion-MNIST dataset easily).*

### Running the Code
To train all the autoencoder configurations, evaluate their losses, and generate the UMAP projections, simply run the application script:
`python app.py`
This will automatically save the best weights for each model as `.pkl` files and display various comparative plots.

## Key Findings

* [cite_start]**Generalization**: Regularization is crucial for generalization[cite: 334]. [cite_start]The overfitting gap (difference between final train and test loss) is smaller for models with L2, dropout, or noise[cite: 114, 115].
* [cite_start]**Reconstruction Quality**: The autoencoders preserve the overall shape and category very well[cite: 124]. [cite_start]Fine details like logos and sharp edges are more blurred in the reconstructions due to compression[cite: 125, 126]. [cite_start]The models are strong on typical examples but struggle with edge cases, such as very bright/dark images or unusual shapes[cite: 141, 142, 143].
* [cite_start]**Latent Space Clustering**: Projecting the 128-dimensional bottleneck down to 2-D using UMAP reveals that images from the same class tend to form tight clusters[cite: 204, 209].
* [cite_start]**Regularization Trade-offs**: While the unregularized baseline model gives slightly sharper reconstructions, it has weaker clustering[cite: 345]. [cite_start]Regularized models sometimes sacrifice a bit of pixel-accuracy but gain a cleaner, more structured latent space[cite: 345]. [cite_start]The combined configuration is a strong overall choice when caring about both reconstruction and the latent space for downstream tasks[cite: 330].