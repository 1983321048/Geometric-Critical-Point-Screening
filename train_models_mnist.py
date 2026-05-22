# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as onp
import jax
import optax
import jax.numpy as jnp
import pickle

# Import MNIST dataset
try:
    from tensorflow.keras.datasets import mnist
except ImportError:
    print("tensorflow not installed, trying torchvision...")
    import torch
    import torchvision
    import os
    
    # Download MNIST using torchvision
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
    ])
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    
    # Convert to numpy arrays
    X_train = train_dataset.data.numpy().reshape(-1, 784).astype(onp.float32) / 255.0
    y_train = train_dataset.targets.numpy()
    X_test = test_dataset.data.numpy().reshape(-1, 784).astype(onp.float32) / 255.0
    y_test = test_dataset.targets.numpy()
    
    mnist = None  # Flag: using torchvision

# Matrix multiplication
def matmul(a,b,c,np=jnp):
    if c is None:
        c = np.zeros(1)

    return np.dot(a,b)+c

seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
onp.random.seed(None)

sizes = list(map(int, sys.argv[1].split("-")))
dimensions = [tuple([x]) for x in sizes]
neuron_count = sizes
ops = [matmul]*(len(sizes)-1)

# Initialize network weights
A = []  # Weight matrices
B = []  # Bias
for i, (op, a, b) in enumerate(zip(ops, sizes, sizes[1:])):
    A.append(onp.random.normal(size=(a,b))/(b**.5))
    B.append(onp.zeros((b,)))

def run(x, A, B):
    """
    Run the neural network forward on the input x using the matrix A,B.
    """
    for i, (op, a, b) in enumerate(zip(ops, A, B)):
        x = op(x, a, b)
        if i < len(sizes) - 2:  # ReLU
            x = x * (x > 0)
    return x

def getinner(x, A, B):
    """
    Get inner layer outputs.
    """
    region = []
    for i, (op, a, b) in enumerate(zip(ops, A, B)):
        x = op(x, a, b)
        region.append(onp.copy(x))
        if i < len(sizes) - 2:
            x = x * (x > 0)
    return region

def loss(params, inputs, targets):
    """
    Compute loss - using numerically stable binary cross-entropy.
    """
    logits = run(inputs, params[0], params[1]).flatten()
    # Numerically stable sigmoid cross entropy:
    # max(logits, 0) - logits * labels + log(1 + exp(-abs(logits)))
    res = jnp.maximum(logits, 0) - logits * targets + jnp.log(1 + jnp.exp(-jnp.abs(logits)))
    return jnp.mean(res)

params = [A, B]

# ============================================
# Load MNIST dataset
# ============================================
print("Loading MNIST dataset...")
if mnist is not None:
    # tensorflow.keras.datasets
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
else:
    # torchvision
    x_train, y_train = X_train, y_train

# Data preprocessing
# Flatten images to vectors and normalize to [-1, 1] (better for ReLU networks)
X = x_train.reshape(x_train.shape[0], -1).astype(onp.float32) / 127.5 - 1.0

# Convert labels to binary classification (class 0 vs 1)
# Modify the mask variable to select different binary class combinations
mask = (y_train == 0) | (y_train == 1)
X = X[mask]
Y = y_train[mask].astype(onp.float32)

print(f"MNIST data: {X.shape[0]} samples, input dim: {X.shape[1]}")
print(f"Class distribution: 0={onp.sum(Y==0)}, 1={onp.sum(Y==1)}")

# Convert to JAX arrays
params_jax = [jnp.array(a) for a in A], [jnp.array(b) for b in B]

# Optimizer - use gradient clipping to prevent gradient explosion
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),  # Gradient clipping
    optax.adam(3e-4)
)
opt_state = optimizer.init(params_jax)

# Compute gradient
loss_grad = jax.grad(loss)

@jax.jit
def update(params, opt_state, batch_x, batch_y):
    grads = loss_grad(params, batch_x, batch_y)
    updates, opt_state = optimizer.update(grads, opt_state)
    new_params = optax.apply_updates(params, updates)
    return new_params, opt_state

# Training parameters
BS = 128  # batch size
EPOCHS = 500

# Training loop
print(f"\nStarting training for {EPOCHS} epochs...")
step = 0
for epoch in range(EPOCHS):
    # Shuffle data
    indices = onp.random.permutation(len(X))
    X_shuffled = X[indices]
    Y_shuffled = Y[indices]
    
    epoch_loss = 0
    num_batches = 0
    for j in range(0, len(X), BS):
        batch_x = X_shuffled[j:j+BS]
        batch_y = Y_shuffled[j:j+BS]
        
        params_jax, opt_state = update(params_jax, opt_state, batch_x, batch_y)
        batch_loss = loss(params_jax, batch_x, batch_y)
        # Check for NaN
        if onp.isnan(batch_loss):
            print(f"\n[ERROR] Epoch {epoch} detected NaN loss, training aborted")
            print("Suggestion: try a smaller learning rate or simpler network architecture")
            exit(1)
        epoch_loss += batch_loss
        num_batches += 1
        step += 1
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch:4d}/{EPOCHS}, Loss: {epoch_loss/num_batches:.4f}")

# Convert back to numpy arrays
params_numpy = [onp.array(p) for p in params_jax[0]], [onp.array(p) for p in params_jax[1]]

# Save model
model_path = "models/" + str(seed) + "_" + "-".join(map(str, sizes)) + ".pkl"
with open(model_path, "wb") as f:
    pickle.dump(params_numpy, f)

print(f"\nModel saved to: {model_path}")
