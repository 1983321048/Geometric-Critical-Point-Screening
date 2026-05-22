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

# Import CIFAR-10 dataset
try:
    from tensorflow.keras.datasets import cifar10
    use_tf = True
except ImportError:
    use_tf = False
    try:
        import torch
        import torchvision
    except ImportError:
        print("Please install tensorflow or torch torchvision")
        exit(1)

# Matrix multiplication
def matmul(a, b, c, np=jnp):
    if c is None:
        c = np.zeros(1)
    return np.dot(a, b) + c

seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
onp.random.seed(None)

sizes = list(map(int, sys.argv[1].split("-")))
dimensions = [tuple([x]) for x in sizes]
neuron_count = sizes
ops = [matmul] * (len(sizes) - 1)

# Initialize network weights
A = []  # Weight matrices
B = []  # Bias
for i, (op, a, b) in enumerate(zip(ops, sizes, sizes[1:])):
    A.append(onp.random.normal(size=(a, b)) / (b ** .5))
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
    Compute loss - using cross-entropy.
    """
    logits = run(inputs, params[0], params[1])
    # Numerically stable softmax + cross-entropy
    logits_stable = logits - jnp.max(logits, axis=-1, keepdims=True)
    exp_logits = jnp.exp(logits_stable)
    probs = exp_logits / jnp.sum(exp_logits, axis=-1, keepdims=True)
    
    # One-hot encoded targets
    res = -jnp.sum(targets * jnp.log(probs + 1e-8), axis=-1)
    return jnp.mean(res)

params = [A, B]

# ============================================
# Load CIFAR-10 dataset
# ============================================
print("Loading CIFAR-10 dataset...")

# Prefer existing local npz cache
local_data_path = "./data/cifar10_data.npz"

if os.path.exists(local_data_path):
    print("Local cache found, loading...")
    data = onp.load(local_data_path)
    X = data['X']
    Y = data['Y']
    print(f"Loaded: {X.shape[0]} samples")
else:
    print("No local cache found, loading from source...")
    
    if use_tf:
        # Using tensorflow
        (x_train, y_train), _ = cifar10.load_data()
        X = x_train.reshape(x_train.shape[0], -1).astype(onp.float32) / 255.0
    else:
        # Using torchvision - load directly from local tar.gz
        import torchvision
        import tarfile
        
        tar_path = "./data/cifar-10-python.tar.gz"
        
        if os.path.exists(tar_path):
            print(f"Found local archive: {tar_path}")
            # Extract and load from tar.gz
            from torchvision.datasets.cifar import CIFAR10
            import tempfile
            
            # Create temporary directory for extraction
            import io
            with tarfile.open(tar_path, 'r:gz') as tar:
                # Extract all files to data/cifar-10-batches-py
                extract_dir = "./data/cifar-10-batches-py"
                tar.extractall("./data")
            
            # Load extracted data
            cifar10_train = CIFAR10(root='./data', train=True, download=False)
            x_train = onp.array([onp.array(img) for img, _ in cifar10_train.dataset])
            y_train = onp.array([label for _, label in cifar10_train])
        else:
            print("No local archive found, downloading...")
            transform = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
            ])
            train_dataset = torchvision.datasets.CIFAR10(
                root='./data', train=True, download=True, transform=transform
            )
            x_train = onp.array([onp.array(img) for img, _ in train_dataset])
            y_train = onp.array([label for _, label in train_dataset])
        
        X = x_train.reshape(x_train.shape[0], -1).astype(onp.float32) / 255.0
    
    y = y_train.flatten()
    num_classes = 10
    Y = onp.eye(num_classes)[y].astype(onp.float32)
    
    # Save local cache
    os.makedirs("./data", exist_ok=True)
    onp.savez(local_data_path, X=X, Y=Y)
    print(f"Dataset cached to: {local_data_path}")

print(f"CIFAR-10 data: {X.shape[0]} samples, input dim: {X.shape[1]}")
print(f"Class distribution: {onp.bincount(Y.argmax(axis=1))}")

# Convert to JAX arrays
params_jax = [jnp.array(a) for a in A], [jnp.array(b) for b in B]

# Optimizer
optimizer = optax.adam(3e-4)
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
        epoch_loss += loss(params_jax, batch_x, batch_y)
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
