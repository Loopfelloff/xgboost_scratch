import os
import sys
import numpy as np
from numpy.typing import NDArray

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name , "..", "class"))

from node import Node

def buildTree(max_depth , reg_lambda , gamma , min_child_weight, feature_instances : NDArray[np.float64] , gradients: NDArray[np.float64], hessians: NDArray[np.float64]):

    G = np.sum(gradients)
    H = np.sum(hessians)

    weight = -G / (H + reg_lambda)

    root_node = Node(feature_instances , gradients, hessians , weight)

    if max_depth == 0 : return root_node    


    m = feature_instances.shape[1] 

    score = -np.inf

    it_value = 0

    optimal_feature_index , optimal_row_index = 0 , 0 

    for k in range(m):
        G_l = 0
        H_l = 0

        order = np.argsort(feature_instances[: , k], kind="stable")

        for pos, j in enumerate(order):              
            G_l += gradients[j]
            H_l += hessians[j] 
            G_r = G - G_l
            H_r = H - H_l

            if pos == len(order) - 1: continue      
            if feature_instances[j, k] == feature_instances[order[pos+1], k]: continue  
            if H_l < min_child_weight or H_r < min_child_weight: continue              

            it_value = ((G_l)**2 / (H_l + reg_lambda )) + ((G_r)**2 / (H_r + reg_lambda)) - ((G)**2 / (H + reg_lambda))

            if it_value > score:                         
                score = it_value
                optimal_feature_index = k
                optimal_row_index = pos                 

    if score == -np.inf: return root_node              
    if (1/2) * (score) - gamma <= 0 : return root_node

    final_order = np.argsort(feature_instances[: , optimal_feature_index] , kind="stable")

    sorted_values = feature_instances[final_order, optimal_feature_index]
    threshold = (sorted_values[optimal_row_index] + sorted_values[optimal_row_index + 1]) / 2
    root_node.setSplit(optimal_feature_index, threshold)

    left_feature_instance = feature_instances[final_order][0 : optimal_row_index+1]
    right_feature_instance = feature_instances[final_order][optimal_row_index+1 : ]

    left_gradients = gradients[final_order][0 : optimal_row_index+1]
    right_gradients = gradients[final_order][optimal_row_index+1 : ]

    left_hessians = hessians[final_order][0 : optimal_row_index+1]
    right_hessians = hessians[final_order][optimal_row_index+1 : ]

    root_node.toLeft(buildTree(max_depth-1, reg_lambda, gamma, min_child_weight, left_feature_instance, left_gradients, left_hessians))
    root_node.toRight(buildTree(max_depth-1, reg_lambda, gamma, min_child_weight, right_feature_instance, right_gradients, right_hessians))

    return root_node

def predict_one(node, x):
    while node.left is not None:
        if x[node.feature_index] <= node.threshold:
            node = node.left
        else:
            node = node.right
    return node.weight


def predict_val(root_node, X: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.array([predict_one(root_node, x) for x in X])
