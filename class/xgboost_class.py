import os
import sys
import numpy as np
from numpy.typing import NDArray

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name , "..", "utlities"))

from tree import buildTree , predict_val
from calculate_loss import returnLoss

class XGBoostRegressor:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,      # eta: shrinks each tree's contribution
        max_depth=3,
        reg_lambda=1.0,         # L2 penalty on leaf values
        gamma=0.0,              # min loss reduction required to make a split
        min_child_weight=1.0,   # min sum of hessians allowed in a leaf
        base_score=None,        # init constant; None -> estimate from y
        random_state=None,
    ):
        # hyperparameters
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.base_score = base_score
        self.random_state = random_state
        # learned state
        self.trees_ = []        # list of fitted trees
        self.base_score_ = None # the actual init constant used

    def train(self ,X:NDArray[np.float64] , y : NDArray[np.float64]):
        if self.base_score is None:
            self.base_score_ = np.mean(y)
        else:
            self.base_score_ = self.base_score

        y_pred = np.full(X.shape[0], self.base_score_)

        for t in range(self.n_estimators):
            g , h = returnLoss(y , y_pred) 
            tree = buildTree(self.max_depth , self.reg_lambda  ,self.gamma , self.min_child_weight , X ,g , h)
            y_pred += self.learning_rate * predict_val(tree , X) 
            self.trees_.append(tree)

    def predict(self , X:NDArray[np.float64]):
        y_pred = np.full(X.shape[0] , self.base_score_)

        for tree in self.trees_:
            y_pred += self.learning_rate * predict_val(tree, X)

        return y_pred
