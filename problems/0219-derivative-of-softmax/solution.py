import numpy as np 
def softmax_derivative(x: list[float]) -> list[list[float]]:
    """
    Compute the Jacobian matrix of the softmax function.
    
    Args:
        x: Input vector of real numbers
        
    Returns:
        Jacobian matrix J where J[i][j] = d(softmax_i)/d(x_j)
    """
    # Your code here
    softmax = np.exp(x)/np.sum(np.exp(x))
    n = len(x)
    res = [[0]*n for _ in np.arange(n)]
    for i in np.arange(n):
        for j in np.arange(n):
            if i == j: 
                res[i][i] = softmax[i]*(1-softmax[i])
            else:
                res[i][j] = -softmax[i]*softmax[j]
    return res

                
    return softmax
    