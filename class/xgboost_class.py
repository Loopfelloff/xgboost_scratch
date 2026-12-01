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
        subsample=1.0,          # row sampling per tree
        colsample_bytree=1.0,   # feature sampling per tree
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
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        # learned state
        self.trees_ = []        # list of fitted trees
        self.base_score_ = None # the actual init constant used
