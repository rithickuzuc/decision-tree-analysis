from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

def visualize_tree(model, feature_names, class_names, filename='tree.png'):
    """Visualize decision tree using matplotlib"""
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=feature_names, class_names=class_names, 
              filled=True, rounded=True, fontsize=10)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Tree visualization saved to {filename}")

def plot_feature_importance(model, feature_names, filename='feature_importance.png'):
    """Plot feature importance"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved to {filename}")
    
    for i in indices:
        print(f"{feature_names[i]}: {importances[i]:.4f}")

def main():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.3, random_state=42
    )
    
    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X_train, y_train)
    
    visualize_tree(clf, data.feature_names, data.target_names)
    plot_feature_importance(clf, data.feature_names)

if __name__ == "__main__":
    main()
