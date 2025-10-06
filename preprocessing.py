import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

def create_windows(X, window_size=128, overlap=0.5):
    """Create sliding windows from time series data.

    Args:
        X (np.array): Input data of shape (samples, timesteps, features)
        window_size (int): Size of each window
        overlap (float): Overlap ratio between windows

    Returns:
        np.array: Windowed data of shape (windows, window_size, features)
    """
    step = int(window_size * (1 - overlap))
    windows = []
    for i in range(0, X.shape[0] - window_size + 1, step):
        window = X[i:i + window_size]
        if window.shape[0] == window_size:
            windows.append(window)
    return np.array(windows)

def extract_features(window):
    """Extract statistical features from a window.

    Features: mean, std, min, max, median, skewness, kurtosis for each axis.

    Args:
        window (np.array): Window of shape (window_size, features)

    Returns:
        np.array: Flattened features
    """
    features = []
    # Limit to first 11 axes (including heart_rate and calories)
    num_axes = min(window.shape[1], 11)
    for axis in range(num_axes):
        axis_data = window[:, axis]
        feat = [
            float(np.mean(axis_data)),
            float(np.std(axis_data)),
            float(np.min(axis_data)),
            float(np.max(axis_data)),
            float(np.median(axis_data)),
            float(stats.skew(axis_data)),
            float(stats.kurtosis(axis_data))
        ]
        # Replace nan/inf with 0
        feat = np.nan_to_num(feat, nan=0, posinf=0, neginf=0)
        features.extend(feat)
    return np.array(features)

def preprocess_data(X_train, X_test, y_train, y_test, window_size=128, overlap=0.5):
    """Preprocess raw data: create windows and extract features.

    Args:
        X_train, X_test (np.array): Raw data shapes (samples, timesteps, features)
        y_train, y_test (np.array): Labels
        window_size (int): Window size
        overlap (float): Overlap ratio

    Returns:
        X_train_feat, X_test_feat, y_train_win, y_test_win
    """
    # Create windows only if data is not already windowed (for raw UCI HAR, it is already windowed with size 128)
    if X_train.ndim == 3 and X_train.shape[1] == window_size:
        X_train_win = X_train
        X_test_win = X_test
        y_train_win = y_train
        y_test_win = y_test
    else:
        # Create windows
        X_train_win = create_windows(X_train, window_size, overlap)
        X_test_win = create_windows(X_test, window_size, overlap)

        # Assign labels to windows (majority vote or first label, here using first for simplicity)
        step = int(window_size * (1 - overlap))
        y_train_win = y_train[::step][:X_train_win.shape[0]]
        y_test_win = y_test[::step][:X_test_win.shape[0]]

    # Extract features
    X_train_feat = np.array([extract_features(win) for win in X_train_win])
    X_test_feat = np.array([extract_features(win) for win in X_test_win])

    # Scale features
    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(X_train_feat)
    X_test_feat = scaler.transform(X_test_feat)

    return X_train_feat, X_test_feat, y_train_win, y_test_win

if __name__ == "__main__":
    from data_loader import load_data
    X_train, X_test, y_train, y_test, _ = load_data(use_raw=True)
    X_train_feat, X_test_feat, y_train_win, y_test_win = preprocess_data(X_train, X_test, y_train, y_test)
    print(f"Preprocessed train shape: {X_train_feat.shape}")
    print(f"Preprocessed test shape: {X_test_feat.shape}")
    print(f"Train labels unique: {np.unique(y_train_win)}")
