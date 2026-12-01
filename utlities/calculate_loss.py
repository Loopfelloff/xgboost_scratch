import numpy as np
from numpy.typing import NDArray

def returnLoss(y : NDArray[np.float64] , y_pred:NDArray[np.float64]):
    return (y_pred - y) , np.full(len(y_pred), np.float64(1))  
