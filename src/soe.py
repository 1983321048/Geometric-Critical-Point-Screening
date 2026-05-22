from src.utils import matmul, KnownT, SAVED_QUERIES, run
from src.global_vars import DIM
from src.analysis_point import show_neuron_value
import numpy as np
import time

def getLocalMatrixAndBias(weights, biases, x0):
    """
    Given the weights and biases up to a certain layer, find the equivalent matrix and bias
    around the vicinity of an input x.
    根据已知层的权重和偏置，在输入 x 的邻域内求解等效矩阵与偏置。
    Parameters
    ----------
    weights:
        A list of weights for the known layers (each of them a 2D array).
    biases:
        A list of biases for the known layers (each of them a 1D array).
    x0:
        A 1D array of inputs (of dimension equal to the second dimension of weights[0])
        OR a 2D array which consists of a vector of inputs (along the first dimension)

    Returns
    -------
    M
        A 2D array representing the local matrix
        OR a 3D array representing one matrix per input (along the first dimension)
    b
        A 1D array representing the local bias vector
        OR a 2D array representing one bias per input (along the first dimension)
    """

    # Special case if x0 is not vectorized
    if len(x0.shape) < 2:
        M, b = getLocalMatrixAndBias(weights, biases, np.array([x0]))
        return M[0], b[0]

    MM = []
    bb = []
    for x0i in x0:
        M = weights[0].copy()
        b = biases[0].copy()
        x = np.matmul(x0i, M) + b
        for layer_id in range(1, len(weights)):
            M_hat = weights[layer_id].copy()
            M_hat[x < 0] = 0
            x = np.matmul(x, M_hat) + biases[layer_id]
            b = np.matmul(b, M_hat) + biases[layer_id]
            M = np.matmul(M, M_hat)

        MM.append(M)
        bb.append(b)

    return np.array(MM), np.array(bb)

def findSign_soe(func, shape, weights, biases, eps=1e-6, tol=None):
    """
    Finds the signs of the neurons corresponding to a given layer, assuming the weights/bias of this layer
    are known up to a global sign and the weights/bias of previous layers are known exactly.

    Parameters
    ----------
    func
        The DNN. func must handle vectorised inputs, i.e., on input
        [x_1, ..., x_n], it must return [DNN(x_1), ..., DNN(x_n)].
    shape : tuple
        The shape of a single input to func.
    weights : 
        A list of weights for the known layers (each of them a 2D array), the
        last of which is given up to a sign in each column
    biases :
        A list of biases for the known layers (each of them a 1D array), the
        last of which is given up to a sign in each column
    eps :
        Small size for the amplitude of random wiggles as a factor of the central value.
    tol :
        Small threshold at which a value is considered zero.

    Returns
    -------
    signs:
        A 1D int array corresponding to the sign of each neuron in the last layer.
    """
    
    print("""
    # STEP 1: Find point x
    # ---------------------------------------------------""")
    t0 = time.time()
    # Number of neurons in current layer
    # 获取当前层神经元的数量
    n = weights[-1].shape[-1]

    # Number of neurons we can fix in the previous layer
    print([weight.shape[0] for weight in weights[:2]] + [weight.shape[0]//2 for weight in weights[2:]])
    N = min( [weight.shape[0] for weight in weights[:2]] + [weight.shape[0]//2 for weight in weights[2:]] )

    # Find a point where n previous-layer neurons are positive
    if len(weights) == 1 and N >= n:
        # For the input layer, we just choose positive inputs
        x = np.ones(shape=shape)
    elif len(weights) == 2 and N >= n:
        # For the first hidden layer we just invert the matrix
        x = np.matmul(1-biases[0][range(N)], np.linalg.pinv(weights[0][:,range(N)])).reshape(shape)
        show_neuron_value(x)
    elif N >= n:
        # For deeper layers, if the network is contractive enough we just guess a good x
        while True:
            x = np.random.rand(*shape)
            M,b = getLocalMatrixAndBias(weights, biases, x.flatten())
            if np.linalg.matrix_rank(M) >= n:
                break
    else:
        # Otherwise we need a way to get a larger dimension
        print("ERROR: network is not contractive enough at hidden layer",len(weights))
        print("Expected dimension:", N)
        print("Required dimension:", n)
        exit(-1)
        # print("Attempting corner-finding variant (this might fail to terminate..)")
        # return findSign_soe2(func, shape, weights, biases, eps, tol)
    tx = time.time()-t0
    print(f"\t Execution time: \t {tx:.6f} seconds.")
        
    print("""
    # STEP 2: Get local matrix M
    # ---------------------------------------------------""")
    t0 = time.time()
    # Local matrix and outpout around this point
    M,b = getLocalMatrixAndBias(weights, biases, x.flatten())
    x = x.reshape((1,)+x.shape)
    y = func(x).flatten()
    tM = time.time()-t0
    print(f"\t Execution time: \t {tM:.2f} seconds.")

    print("""
    # STEP 3: Collect system of equations (parallelizable)
    # ---------------------------------------------------""")
    t0 = time.time()
    # Get system of equations
    X = []
    Y = []
    for i in range(n):
        wiggle = eps*np.random.uniform(low=-1, high=1, size=(1, shape))
        X.append(np.matmul(wiggle.flatten(), M))
        Y.append((func(x+wiggle).flatten() - y).flatten())
    tE = time.time()-t0
    print(f"\t Execution time: \t {tE:.2f}seconds \t {(tE/n):.6f} seconds parallelized.")

    print("""
    # STEP 4: Solve system of equations
    # ---------------------------------------------------""")
    t0 = time.time()
    # Solve system of equations
    X = np.array(X)
    Y = np.array(Y)
    a = np.matmul(np.linalg.pinv(X), Y)
    tS = time.time()-t0
    print(f"\t Execution time: \t {tS:.2f} seconds.")
    print(f"Total Execution Time {(tx+tM+tE+tS):.2f} seconds, respectively {(tx+tM+tE/n+tS):.2f} parallelized runtime.")

    if not tol:
        tol = 10**(np.mean(np.log10(np.abs(a))))
    
    # Assign signs according to the size of the coefficients
    signs = []
    for coefficient in a:
        if np.abs(coefficient) < tol:
            signs.append(-1)
        else:
            signs.append(1)
    
    # Flip signs if the predicted value at x was negative
    signs *= np.sign(np.matmul(x.flatten(), M) + b)
    new_signs = [1 if i == 1 else -1 for i in signs]
    return new_signs