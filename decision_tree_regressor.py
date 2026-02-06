from sklearn.tree import DecisionTreeRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

class DTRegressor:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.model = DecisionTreeRegressor(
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
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        return mse, r2

def run_regression():
    X, y = make_regression(n_samples=1000, n_features=8, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    regressor = DTRegressor()
    regressor.train(X_train, y_train)
    mse, r2 = regressor.evaluate(X_test, y_test)
    
    print(f"MSE: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return regressor

if __name__ == "__main__":
    run_regression()
