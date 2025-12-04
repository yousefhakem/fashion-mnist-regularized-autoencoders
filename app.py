import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
import pickle
import os

# Load Fashion MNIST dataset
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Preprocess: normalize to [0, 1] and flatten
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")


class RegularizedAutoencoder:
    """Autoencoder with multiple regularization techniques"""
    
    def __init__(self, input_dim=784, hidden_dims=[512, 128, 512], 
                 activation='relu', output_activation='sigmoid',
                 l2_lambda=0.0, l1_lambda=0.0, dropout_rate=0.0,
                 noise_factor=0.0):
        """
        Initialize autoencoder with regularization
        
        Parameters:
        -----------
        input_dim : int
            Input dimension (784 for 28x28 images)
        hidden_dims : list
            List of hidden layer dimensions [encoder1, bottleneck, decoder1]
        activation : str
            Activation function for hidden layers ('relu' or 'tanh')
        output_activation : str
            Activation for output layer ('sigmoid' or 'tanh')
        l2_lambda : float
            L2 regularization strength (weight decay)
        l1_lambda : float
            L1 regularization strength (sparsity)
        dropout_rate : float
            Dropout probability (0.0 to 1.0)
        noise_factor : float
            Noise injection factor for denoising autoencoder
        """
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.activation_name = activation
        self.output_activation_name = output_activation
        self.l2_lambda = l2_lambda
        self.l1_lambda = l1_lambda
        self.dropout_rate = dropout_rate
        self.noise_factor = noise_factor
        
        # Initialize weights with Xavier initialization
        self.W1 = np.random.randn(input_dim, hidden_dims[0]) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dims[0]))
        
        self.W2 = np.random.randn(hidden_dims[0], hidden_dims[1]) * np.sqrt(2.0 / hidden_dims[0])
        self.b2 = np.zeros((1, hidden_dims[1]))
        
        self.W3 = np.random.randn(hidden_dims[1], hidden_dims[2]) * np.sqrt(2.0 / hidden_dims[1])
        self.b3 = np.zeros((1, hidden_dims[2]))
        
        self.W4 = np.random.randn(hidden_dims[2], input_dim) * np.sqrt(2.0 / hidden_dims[2])
        self.b4 = np.zeros((1, input_dim))
        
        # Training history
        self.train_losses = []
        self.test_losses = []
        self.best_test_loss = float('inf')
        self.best_weights = None
        self.patience_counter = 0
        
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def tanh(self, x):
        return np.tanh(x)
    
    def tanh_derivative(self, x):
        return 1 - np.tanh(x) ** 2
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def get_activation(self):
        if self.activation_name == 'relu':
            return self.relu
        elif self.activation_name == 'tanh':
            return self.tanh
        else:
            return self.relu
    
    def get_activation_derivative(self):
        if self.activation_name == 'relu':
            return self.relu_derivative
        elif self.activation_name == 'tanh':
            return self.tanh_derivative
        else:
            return self.relu_derivative
    
    def get_output_activation(self):
        if self.output_activation_name == 'sigmoid':
            return self.sigmoid
        elif self.output_activation_name == 'tanh':
            return self.tanh
        else:
            return self.sigmoid
    
    def apply_dropout(self, x, training=True):
        """Apply dropout regularization"""
        if training and self.dropout_rate > 0:
            mask = np.random.binomial(1, 1 - self.dropout_rate, size=x.shape)
            return x * mask / (1 - self.dropout_rate)
        return x
    
    def add_noise(self, x):
        """Add Gaussian noise to input (denoising autoencoder)"""
        if self.noise_factor > 0:
            noise = np.random.normal(0, self.noise_factor, x.shape)
            noisy_x = x + noise
            return np.clip(noisy_x, 0, 1)
        return x
    
    def forward(self, X, training=False):
        """Forward pass through the network"""
        activation = self.get_activation()
        output_activation = self.get_output_activation()
        
        # Add noise to input during training (denoising autoencoder)
        if training:
            X_input = self.add_noise(X)
        else:
            X_input = X
        
        # Encoder layer 1
        self.z1 = X_input @ self.W1 + self.b1
        self.a1 = activation(self.z1)
        self.a1 = self.apply_dropout(self.a1, training)
        
        # Encoder layer 2 (bottleneck)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = activation(self.z2)
        self.a2 = self.apply_dropout(self.a2, training)
        
        # Decoder layer 1
        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = activation(self.z3)
        self.a3 = self.apply_dropout(self.a3, training)
        
        # Decoder layer 2 (output)
        self.z4 = self.a3 @ self.W4 + self.b4
        self.output = output_activation(self.z4)
        
        return self.output
    
    def backward(self, X, y, learning_rate):
        """Backward pass with gradient descent"""
        m = X.shape[0]
        activation_derivative = self.get_activation_derivative()
        
        # Output layer gradient
        if self.output_activation_name == 'sigmoid':
            dz4 = self.output - y
        else:
            dz4 = (self.output - y) * self.tanh_derivative(self.z4)
        
        # Add L2 regularization (weight decay)
        l2_reg_W4 = self.l2_lambda * self.W4 if self.l2_lambda > 0 else 0
        # Add L1 regularization (sparsity)
        l1_reg_W4 = self.l1_lambda * np.sign(self.W4) if self.l1_lambda > 0 else 0
        
        dW4 = (self.a3.T @ dz4) / m + l2_reg_W4 + l1_reg_W4
        db4 = np.sum(dz4, axis=0, keepdims=True) / m
        
        # Decoder layer 1 gradient
        da3 = dz4 @ self.W4.T
        dz3 = da3 * activation_derivative(self.z3)
        
        l2_reg_W3 = self.l2_lambda * self.W3 if self.l2_lambda > 0 else 0
        l1_reg_W3 = self.l1_lambda * np.sign(self.W3) if self.l1_lambda > 0 else 0
        
        dW3 = (self.a2.T @ dz3) / m + l2_reg_W3 + l1_reg_W3
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        # Encoder layer 2 gradient
        da2 = dz3 @ self.W3.T
        dz2 = da2 * activation_derivative(self.z2)
        
        l2_reg_W2 = self.l2_lambda * self.W2 if self.l2_lambda > 0 else 0
        l1_reg_W2 = self.l1_lambda * np.sign(self.W2) if self.l1_lambda > 0 else 0
        
        dW2 = (self.a1.T @ dz2) / m + l2_reg_W2 + l1_reg_W2
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Encoder layer 1 gradient
        da1 = dz2 @ self.W2.T
        dz1 = da1 * activation_derivative(self.z1)
        
        l2_reg_W1 = self.l2_lambda * self.W1 if self.l2_lambda > 0 else 0
        l1_reg_W1 = self.l1_lambda * np.sign(self.W1) if self.l1_lambda > 0 else 0
        
        dW1 = (X.T @ dz1) / m + l2_reg_W1 + l1_reg_W1
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Update weights
        self.W4 -= learning_rate * dW4
        self.b4 -= learning_rate * db4
        self.W3 -= learning_rate * dW3
        self.b3 -= learning_rate * db3
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
    
    def compute_loss(self, X, y):
        """Compute Mean Squared Error loss with regularization"""
        predictions = self.forward(X, training=False)
        mse_loss = np.mean((predictions - y) ** 2)
        
        reg_loss = 0
        if self.l2_lambda > 0:
            reg_loss += self.l2_lambda * (np.sum(self.W1**2) + np.sum(self.W2**2) + 
                                          np.sum(self.W3**2) + np.sum(self.W4**2))
        if self.l1_lambda > 0:
            reg_loss += self.l1_lambda * (np.sum(np.abs(self.W1)) + np.sum(np.abs(self.W2)) + 
                                          np.sum(np.abs(self.W3)) + np.sum(np.abs(self.W4)))
        
        return mse_loss + reg_loss
    
    def save_best_weights(self):
        """Save current weights as best weights"""
        self.best_weights = {
            'W1': self.W1.copy(), 'b1': self.b1.copy(),
            'W2': self.W2.copy(), 'b2': self.b2.copy(),
            'W3': self.W3.copy(), 'b3': self.b3.copy(),
            'W4': self.W4.copy(), 'b4': self.b4.copy()
        }
    
    def restore_best_weights(self):
        """Restore best weights"""
        if self.best_weights is not None:
            self.W1 = self.best_weights['W1'].copy()
            self.b1 = self.best_weights['b1'].copy()
            self.W2 = self.best_weights['W2'].copy()
            self.b2 = self.best_weights['b2'].copy()
            self.W3 = self.best_weights['W3'].copy()
            self.b3 = self.best_weights['b3'].copy()
            self.W4 = self.best_weights['W4'].copy()
            self.b4 = self.best_weights['b4'].copy()
    
    def train(self, X_train, X_test, epochs=50, batch_size=256, 
              learning_rate=0.001, early_stopping_patience=10, verbose=True):
        """
        Train the autoencoder with early stopping
        
        Parameters:
        -----------
        early_stopping_patience : int
            Number of epochs to wait before stopping if no improvement
        """
        n_batches = len(X_train) // batch_size
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(len(X_train))
            X_shuffled = X_train[indices]
            
            epoch_loss = 0
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size
                X_batch = X_shuffled[start_idx:end_idx]
                
                # Forward and backward pass
                self.forward(X_batch, training=True)
                self.backward(X_batch, X_batch, learning_rate)
                
                epoch_loss += self.compute_loss(X_batch, X_batch)
            
            # Compute average losses
            train_loss = epoch_loss / n_batches
            test_loss = self.compute_loss(X_test, X_test)
            
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            
            # Early stopping check
            if test_loss < self.best_test_loss:
                self.best_test_loss = test_loss
                self.save_best_weights()
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, "
                      f"Test Loss: {test_loss:.6f}, Patience: {self.patience_counter}/{early_stopping_patience}")
            
            # Early stopping
            if self.patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                print(f"Best test loss: {self.best_test_loss:.6f}")
                self.restore_best_weights()
                break
        
        return self.train_losses, self.test_losses
    
    def encode(self, X):
        """Get bottleneck representation"""
        activation = self.get_activation()
        z1 = X @ self.W1 + self.b1
        a1 = activation(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = activation(z2)
        return a2
    
    def save(self, filepath):
        """Save the model to a file"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        model_data = {
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'activation': self.activation_name,
            'output_activation': self.output_activation_name,
            'l2_lambda': self.l2_lambda,
            'l1_lambda': self.l1_lambda,
            'dropout_rate': self.dropout_rate,
            'noise_factor': self.noise_factor,
            'W1': self.W1, 'b1': self.b1,
            'W2': self.W2, 'b2': self.b2,
            'W3': self.W3, 'b3': self.b3,
            'W4': self.W4, 'b4': self.b4,
            'train_losses': self.train_losses,
            'test_losses': self.test_losses
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to: {filepath}")


# ============================================================================
# TRAIN MULTIPLE MODELS WITH DIFFERENT REGULARIZATIONS
# ============================================================================

print("\n" + "="*80)
print("TRAINING AUTOENCODERS WITH DIFFERENT REGULARIZATION TECHNIQUES")
print("="*80)

models = {}

# Model 1: Baseline (No regularization)
print("\n" + "-"*80)
print("MODEL 1: BASELINE (No Regularization)")
print("-"*80)
models['baseline'] = RegularizedAutoencoder(
    hidden_dims=[512, 128, 512],
    l2_lambda=0.0,
    l1_lambda=0.0,
    dropout_rate=0.0,
    noise_factor=0.0
)
models['baseline'].train(x_train, x_test, epochs=100, batch_size=256, 
                         learning_rate=0.001, early_stopping_patience=15, verbose=True)
models['baseline'].save('model_baseline.pkl')

# Model 2: L2 Regularization (Weight Decay) + Early Stopping
print("\n" + "-"*80)
print("MODEL 2: L2 REGULARIZATION + EARLY STOPPING")
print("Regularization: Parameter Norm Penalty (L2)")
print("-"*80)
models['l2'] = RegularizedAutoencoder(
    hidden_dims=[512, 128, 512],
    l2_lambda=0.0001,  # L2 regularization
    l1_lambda=0.0,
    dropout_rate=0.0,
    noise_factor=0.0
)
models['l2'].train(x_train, x_test, epochs=100, batch_size=256, 
                   learning_rate=0.001, early_stopping_patience=15, verbose=True)
models['l2'].save('model_l2.pkl')

# Model 3: Dropout + Early Stopping
print("\n" + "-"*80)
print("MODEL 3: DROPOUT + EARLY STOPPING")
print("Regularization: Dropout (randomly zero out neurons)")
print("-"*80)
models['dropout'] = RegularizedAutoencoder(
    hidden_dims=[512, 128, 512],
    l2_lambda=0.0,
    l1_lambda=0.0,
    dropout_rate=0.3,  # 30% dropout
    noise_factor=0.0
)
models['dropout'].train(x_train, x_test, epochs=100, batch_size=256, 
                        learning_rate=0.001, early_stopping_patience=15, verbose=True)
models['dropout'].save('model_dropout.pkl')

# Model 4: Noise Injection (Denoising Autoencoder) + L1 Regularization
print("\n" + "-"*80)
print("MODEL 4: NOISE INJECTION + L1 REGULARIZATION")
print("Regularization: Injecting Noise + Parameter Norm Penalty (L1)")
print("-"*80)
models['noise_l1'] = RegularizedAutoencoder(
    hidden_dims=[512, 128, 512],
    l2_lambda=0.0,
    l1_lambda=0.00005,  # L1 regularization (sparsity)
    dropout_rate=0.0,
    noise_factor=0.2  # Add Gaussian noise
)
models['noise_l1'].train(x_train, x_test, epochs=100, batch_size=256, 
                         learning_rate=0.001, early_stopping_patience=15, verbose=True)
models['noise_l1'].save('model_noise_l1.pkl')

# Model 5: Combined Regularization (L2 + Dropout + Noise)
print("\n" + "-"*80)
print("MODEL 5: COMBINED REGULARIZATION")
print("Regularization: L2 + Dropout + Noise Injection + Early Stopping")
print("-"*80)
models['combined'] = RegularizedAutoencoder(
    hidden_dims=[512, 128, 512],
    l2_lambda=0.00005,
    l1_lambda=0.0,
    dropout_rate=0.2,
    noise_factor=0.15
)
models['combined'].train(x_train, x_test, epochs=100, batch_size=256, 
                         learning_rate=0.001, early_stopping_patience=15, verbose=True)
models['combined'].save('model_combined.pkl')


# ============================================================================
# COMPARE TRAINING CURVES
# ============================================================================

print("\n" + "="*80)
print("COMPARING TRAINING CURVES")
print("="*80)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Training loss comparison
for name, model in models.items():
    axes[0].plot(model.train_losses, label=name, linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Training Loss', fontsize=12)
axes[0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Test loss comparison
for name, model in models.items():
    axes[1].plot(model.test_losses, label=name, linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Test Loss', fontsize=12)
axes[1].set_title('Test Loss Comparison (Generalization)', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================================
# ENCODE TEST DATA FOR UMAP VISUALIZATION
# ============================================================================

print("\n" + "="*80)
print("ENCODING TEST DATA WITH ALL MODELS")
print("="*80)

encodings = {}
for name, model in models.items():
    print(f"Encoding with {name} model...")
    encodings[name] = model.encode(x_test)
    print(f"  Shape: {encodings[name].shape}")


# ============================================================================
# UMAP VISUALIZATION AND COMPARISON
# ============================================================================

try:
    import umap
    from sklearn.metrics import silhouette_score
except ImportError:
    print("Installing UMAP...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'umap-learn'])
    import umap
    from sklearn.metrics import silhouette_score

class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

print("\n" + "="*80)
print("UMAP VISUALIZATION: COMPARING ALL MODELS")
print("="*80)

# Apply UMAP to all encodings
embeddings = {}
silhouette_scores = {}

for name in models.keys():
    print(f"\nApplying UMAP to {name} encoding...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, 
                        metric='euclidean', random_state=42)
    embeddings[name] = reducer.fit_transform(encodings[name])
    
    # Calculate silhouette score
    silhouette_scores[name] = silhouette_score(embeddings[name], y_test)
    print(f"  Silhouette Score: {silhouette_scores[name]:.4f}")

# Plot all UMAP projections
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('UMAP Projections: Comparing Regularization Techniques', 
             fontsize=16, fontweight='bold')

for idx, (name, embedding) in enumerate(embeddings.items()):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], 
                        c=y_test, cmap='tab10', s=2, alpha=0.6)
    ax.set_title(f'{name.upper()}\nSilhouette: {silhouette_scores[name]:.4f}', 
                fontsize=12, fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=10)
    ax.set_ylabel('UMAP 2', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if col == 2:
        cbar = plt.colorbar(scatter, ax=ax, ticks=range(10))
        cbar.ax.set_yticklabels(class_names, fontsize=7)

plt.tight_layout()
plt.show()

# Detailed comparison for each class
for model_name in models.keys():
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'UMAP Projection: {model_name.upper()} Model - Individual Classes', 
                fontsize=16, fontweight='bold')
    
    for i in range(10):
        row = i // 5
        col = i % 5
        ax = axes[row, col]
        
        mask = y_test == i
        ax.scatter(embeddings[model_name][~mask, 0], embeddings[model_name][~mask, 1], 
                  c='lightgray', s=1, alpha=0.3)
        ax.scatter(embeddings[model_name][mask, 0], embeddings[model_name][mask, 1], 
                  c=f'C{i}', s=3, alpha=0.8)
        
        ax.set_title(f'{class_names[i]} ({np.sum(mask)} samples)', fontweight='bold')
        ax.set_xlabel('UMAP 1', fontsize=9)
        ax.set_ylabel('UMAP 2', fontsize=9)
        ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# QUANTITATIVE COMPARISON
# ============================================================================

print("\n" + "="*80)
print("QUANTITATIVE COMPARISON OF MODELS")
print("="*80)

comparison_data = []
for name, model in models.items():
    final_train_loss = model.train_losses[-1]
    final_test_loss = model.test_losses[-1]
    best_test_loss = model.best_test_loss
    silhouette = silhouette_scores[name]
    
    comparison_data.append({
        'Model': name,
        'Final Train Loss': final_train_loss,
        'Final Test Loss': final_test_loss,
        'Best Test Loss': best_test_loss,
        'Silhouette Score': silhouette,
        'Epochs Trained': len(model.train_losses)
    })
    
    print(f"\n{name.upper()}:")
    print(f"  Final Train Loss:    {final_train_loss:.6f}")
    print(f"  Final Test Loss:     {final_test_loss:.6f}")
    print(f"  Best Test Loss:      {best_test_loss:.6f}")
    print(f"  Silhouette Score:    {silhouette:.4f}")
    print(f"  Epochs Trained:      {len(model.train_losses)}")
    print(f"  Overfitting Gap:     {abs(final_train_loss - final_test_loss):.6f}")

# Bar chart comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

model_names = [d['Model'] for d in comparison_data]

# Final test loss
axes[0, 0].bar(model_names, [d['Final Test Loss'] for d in comparison_data], color='steelblue')
axes[0, 0].set_ylabel('Loss', fontsize=11)
axes[0, 0].set_title('Final Test Loss (Lower is Better)', fontsize=12, fontweight='bold')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Silhouette score
axes[0, 1].bar(model_names, [d['Silhouette Score'] for d in comparison_data], color='coral')
axes[0, 1].set_ylabel('Score', fontsize=11)
axes[0, 1].set_title('Silhouette Score (Higher is Better)', fontsize=12, fontweight='bold')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Overfitting gap
overfitting_gaps = [abs(d['Final Train Loss'] - d['Final Test Loss']) for d in comparison_data]
axes[1, 0].bar(model_names, overfitting_gaps, color='mediumseagreen')
axes[1, 0].set_ylabel('Gap', fontsize=11)
axes[1, 0].set_title('Overfitting Gap (Lower is Better)', fontsize=12, fontweight='bold')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Epochs trained
axes[1, 1].bar(model_names, [d['Epochs Trained'] for d in comparison_data], color='mediumpurple')
axes[1, 1].set_ylabel('Epochs', fontsize=11)
axes[1, 1].set_title('Number of Epochs Trained', fontsize=12, fontweight='bold')
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\n" + "="*80)