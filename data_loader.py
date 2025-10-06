import os
import requests
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
DATA_DIR = "data/raw"
EXTRACT_DIR = os.path.join(DATA_DIR, "UCI HAR Dataset")

def download_data():
    """Download and extract the UCI HAR dataset if not already present."""
    if not os.path.exists(EXTRACT_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        zip_path = os.path.join(DATA_DIR, "UCI_HAR_Dataset.zip")
        print("Downloading UCI HAR Dataset...")
        response = requests.get(DATA_URL)
        with open(zip_path, 'wb') as f:
            f.write(response.content)
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        os.remove(zip_path)
        print("Dataset downloaded and extracted.")

def load_data(use_raw=True):
    """Load the UCI HAR dataset.

    Args:
        use_raw (bool): If True, use raw inertial signals. If False, use preprocessed features.

    Returns:
        X_train, X_test, y_train, y_test, activity_labels
    """
    download_data()

    if use_raw:
        # Load raw inertial signals
        def load_signals(filepath):
            signals = []
            with open(filepath, 'r') as f:
                for line in f:
                    signals.append([float(x) for x in line.split()])
            return np.array(signals)

        # Load training data
        X_train = []
        for signal in ['body_acc_x_train.txt', 'body_acc_y_train.txt', 'body_acc_z_train.txt',
                       'body_gyro_x_train.txt', 'body_gyro_y_train.txt', 'body_gyro_z_train.txt',
                       'total_acc_x_train.txt', 'total_acc_y_train.txt', 'total_acc_z_train.txt']:
            path = os.path.join(EXTRACT_DIR, 'train', 'Inertial Signals', signal)
            X_train.append(load_signals(path))
        X_train = np.transpose(X_train, (1, 2, 0))  # Shape: (samples, timesteps, features)

        # Load test data
        X_test = []
        for signal in ['body_acc_x_test.txt', 'body_acc_y_test.txt', 'body_acc_z_test.txt',
                       'body_gyro_x_test.txt', 'body_gyro_y_test.txt', 'body_gyro_z_test.txt',
                       'total_acc_x_test.txt', 'total_acc_y_test.txt', 'total_acc_z_test.txt']:
            path = os.path.join(EXTRACT_DIR, 'test', 'Inertial Signals', signal)
            X_test.append(load_signals(path))
        X_test = np.transpose(X_test, (1, 2, 0))

    else:
        # Load preprocessed features
        X_train = pd.read_csv(os.path.join(EXTRACT_DIR, 'train', 'X_train.txt'), delim_whitespace=True, header=None).values
        X_test = pd.read_csv(os.path.join(EXTRACT_DIR, 'test', 'X_test.txt'), delim_whitespace=True, header=None).values

    # Load labels
    y_train = pd.read_csv(os.path.join(EXTRACT_DIR, 'train', 'y_train.txt'), delim_whitespace=True, header=None).values.flatten() - 1  # 0-indexed
    y_test = pd.read_csv(os.path.join(EXTRACT_DIR, 'test', 'y_test.txt'), delim_whitespace=True, header=None).values.flatten() - 1

    # Load activity labels
    activity_labels = {}
    with open(os.path.join(EXTRACT_DIR, 'activity_labels.txt'), 'r') as f:
        for line in f:
            parts = line.split()
            activity_labels[int(parts[0]) - 1] = parts[1]

    return X_train, X_test, y_train, y_test, activity_labels

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, labels = load_data()
    print(f"Train data shape: {X_train.shape}, labels: {len(np.unique(y_train))}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Activity labels: {labels}")
