import numpy as np
import os
from src.models import SimpleModel, ComplexModel
from src.preprocessing import extract_features, preprocess_data

def predict_activity(X, model_type='simple', window_size=128):
    """Predict activity from raw sensor data.

    Args:
        X (np.array): Raw sensor data of shape (timesteps, features)
        model_type (str): 'simple' or 'complex'
        window_size (int): Window size for preprocessing

    Returns:
        str: Predicted activity
    """
    activity_labels = {0: 'WALKING', 1: 'WALKING_UPSTAIRS', 2: 'WALKING_DOWNSTAIRS',
                       3: 'SITTING', 4: 'STANDING', 5: 'LAYING'}

    if model_type == 'simple':
        # Extract features from the entire window
        if X.shape[0] >= window_size:
            window = X[:window_size]
        else:
            # Pad if necessary
            window = np.pad(X, ((0, window_size - X.shape[0]), (0, 0)), mode='constant')
        features = extract_features(window).reshape(1, -1)

        model = SimpleModel()
        model.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'simple_model.pkl'))
        pred = model.predict(features)[0]

    elif model_type == 'complex':
        if X.shape[0] >= window_size:
            window = X[:window_size].reshape(1, window_size, -1)
        else:
            window = np.pad(X, ((0, window_size - X.shape[0]), (0, 0)), mode='constant').reshape(1, window_size, -1)

        model = ComplexModel(input_shape=(window_size, X.shape[1]), num_classes=6)
        model.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'complex_model.h5'))
        pred = model.predict(window)[0]

    return activity_labels[pred]

if __name__ == "__main__":
    # Example: simulate some data
    np.random.seed(42)
    # Simulate walking data (random for demo)
    X_sample = np.random.randn(128, 9) * 0.5 + np.array([0, 0, 1, 0, 0, 0, 0, 0, 9.8])  # Add gravity
    predicted = predict_activity(X_sample, model_type='simple')
    print(f"Predicted activity: {predicted}")
