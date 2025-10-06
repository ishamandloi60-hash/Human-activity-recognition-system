import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_data
from preprocessing import preprocess_data
from models import SimpleModel, ComplexModel

def evaluate_models():
    """Evaluate both models on test data."""
    print("Loading data...")
    X_train, X_test, y_train, y_test, activity_labels = load_data(use_raw=True)
    X_train_feat, X_test_feat, y_train_win, y_test_win = preprocess_data(X_train, X_test, y_train, y_test)

    # Load simple model
    simple_model = SimpleModel()
    simple_model.load('models/simple_model.pkl')
    y_pred_simple = simple_model.predict(X_test_feat)

    print("Simple Model Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test_win, y_pred_simple):.4f}")
    print(classification_report(y_test_win, y_pred_simple, target_names=list(activity_labels.values())))

    # Confusion matrix for simple
    cm_simple = confusion_matrix(y_test_win, y_pred_simple)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_simple, annot=True, fmt='d', xticklabels=activity_labels.values(), yticklabels=activity_labels.values())
    plt.title('Confusion Matrix - Simple Model')
    plt.savefig('results/simple_cm.png')
    plt.show()

    # Load complex model
    complex_model = ComplexModel(input_shape=(128, 9), num_classes=6)
    complex_model.load('models/complex_model.h5')
    X_test_cnn = X_test[:len(y_test_win)]
    y_pred_complex = complex_model.predict(X_test_cnn)

    print("Complex Model Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test_win, y_pred_complex):.4f}")
    print(classification_report(y_test_win, y_pred_complex, target_names=list(activity_labels.values())))

    # Confusion matrix for complex
    cm_complex = confusion_matrix(y_test_win, y_pred_complex)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_complex, annot=True, fmt='d', xticklabels=activity_labels.values(), yticklabels=activity_labels.values())
    plt.title('Confusion Matrix - Complex Model')
    plt.savefig('results/complex_cm.png')
    plt.show()

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    evaluate_models()
