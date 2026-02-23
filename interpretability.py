"""
ML Model Interpretability for Healthcare
Feature importance analysis and model validation pipeline.
Author: Shaheda Tawakalyar
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def load_data():
    """Load breast cancer dataset (healthcare-adjacent)."""
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = data.feature_names
    return X, y, feature_names


def train_model(X_train, y_train):
    """Train Random Forest classifier."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def get_feature_importance(model, feature_names):
    """Extract and rank feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    ranked = []
    for i in indices:
        ranked.append((feature_names[i], importances[i]))
    return ranked


def validate_model(model, X_test, y_test):
    """Model validation metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Malignant', 'Benign'])
    return accuracy, report


def main():
    print("ML Interpretability Pipeline - Healthcare Application")
    print("=" * 55)
    
    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n1. Training model...")
    model = train_model(X_train, y_train)
    
    print("2. Model validation:")
    accuracy, report = validate_model(model, X_test, y_test)
    print(f"   Accuracy: {accuracy:.2%}")
    print("\n   Classification Report:")
    print(report)
    
    print("3. Feature importance (top 10):")
    ranked = get_feature_importance(model, feature_names)
    for i, (name, imp) in enumerate(ranked[:10], 1):
        bar = "█" * int(imp * 50) + "░" * (50 - int(imp * 50))
        print(f"   {i:2}. {name[:25]:<25} {imp:.3f} {bar}")
    
    print("\n4. Most influential features for prediction:")
    top_3 = [r[0] for r in ranked[:3]]
    print(f"   {', '.join(top_3)}")
    
    return model, ranked


if __name__ == "__main__":
    model, importances = main()
