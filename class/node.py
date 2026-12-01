from numpy.typing import NDArray
import numpy as np
class Node:
    def __init__(
        self,
        feature_instances : NDArray[np.float64],
        gradients: NDArray[np.float64],
        hessians: NDArray[np.float64],
        weight
        ):

        self.feature_instances = feature_instances
        self.gradients = gradients
        self.hessians = hessians
        self.weight = weight
        self.left = None
        self.right = None

    def toLeft(self , left_node):
        self.left = left_node

    def toRight(self, right_node):
        self.right = right_node

    def setSplit(self, feature_index, threshold):
        self.feature_index = feature_index
        self.threshold = threshold
