from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
import numpy as np

class PrunedDecisionTree:
    def __init__(self):
        self.model = None
        
    def pre_pruning(self, X_train, y_train, max_depth=3, min_samples_split=10):
        """Pre-pruning: Limit tree growth during construction"""
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=5,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        return self.model
    
    def post_pruning(self, X_train, y_train, X_val, y_val):
        """Post-pruning: Use cost complexity pruning"""
        clf = DecisionTreeClassifier(random_state=42)
        path = clf.cost_complexity_pruning_path(X_train, y_train)
        ccp_alphas = path.ccp_alphas[:-1]
        
        best_alpha = 0
        best_score = 0
        
        for alpha in ccp_alphas:
            clf = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
            clf.fit(X_train, y_train)
            score = accuracy_score(y_val, clf.predict(X_val))
            if score > best_score:
                best_score = score
                best_alpha = alpha
        
        self.model = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=42)
        self.model.fit(X_train, y_train)
        return self.model

def compare_pruning():
    data = load_iris()
    X_train, X_temp, y_train, y_temp = train_test_split(
        data.data, data.target, test_size=0.4, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    # No pruning
    clf_no_prune = DecisionTreeClassifier(random_state=42)
    clf_no_prune.fit(X_train, y_train)
    acc_no_prune = accuracy_score(y_test, clf_no_prune.predict(X_test))
    
    # Pre-pruning
    pruner = PrunedDecisionTree()
    pruner.pre_pruning(X_train, y_train)
    acc_pre = accuracy_score(y_test, pruner.model.predict(X_test))
    
    # Post-pruning
    pruner.post_pruning(X_train, y_train, X_val, y_val)
    acc_post = accuracy_score(y_test, pruner.model.predict(X_test))
    
    print(f"No Pruning Accuracy: {acc_no_prune:.4f}")
    print(f"Pre-Pruning Accuracy: {acc_pre:.4f}")
    print(f"Post-Pruning Accuracy: {acc_post:.4f}")
    
    return clf_no_prune, pruner.model

if __name__ == "__main__":
    compare_pruning()
