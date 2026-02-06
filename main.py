"""
Main script to run all decision tree experiments
"""
from decision_tree_classifier import compare_criteria
from decision_tree_regressor import run_regression
from pruning_techniques import compare_pruning
from visualization import main as visualize_main

def main():
    print("=" * 60)
    print("DECISION TREE PREDICTIVE ANALYSIS")
    print("=" * 60)
    
    print("\n1. CLASSIFICATION: Gini vs Entropy")
    print("-" * 60)
    compare_criteria()
    
    print("\n2. REGRESSION")
    print("-" * 60)
    run_regression()
    
    print("\n3. PRUNING TECHNIQUES")
    print("-" * 60)
    compare_pruning()
    
    print("\n4. VISUALIZATION & FEATURE IMPORTANCE")
    print("-" * 60)
    visualize_main()
    
    print("\n" + "=" * 60)
    print("All experiments completed successfully!")
    print("Check generated PNG files for visualizations.")
    print("=" * 60)

if __name__ == "__main__":
    main()
