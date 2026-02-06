from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

class DTClassifier:
    def __init__(self, criterion='gini', max_depth=None, min_samples_split=2):
        self.model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        
    def predict(self, X_test):
        return self.model.predict(X_test)
    
    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions)
        return accuracy, report

def compare_criteria():
    # Load dataset
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.3, random_state=42
    )
    
    # Gini Index
    clf_gini = DTClassifier(criterion='gini')
    clf_gini.train(X_train, y_train)
    acc_gini, _ = clf_gini.evaluate(X_test, y_test)
    
    # Entropy
    clf_entropy = DTClassifier(criterion='entropy')
    clf_entropy.train(X_train, y_train)
    acc_entropy, _ = clf_entropy.evaluate(X_test, y_test)
    
    print(f"Gini Index Accuracy: {acc_gini:.4f}")
    print(f"Entropy Accuracy: {acc_entropy:.4f}")
    
    return clf_gini, clf_entropy

if __name__ == "__main__":
    compare_criteria()
