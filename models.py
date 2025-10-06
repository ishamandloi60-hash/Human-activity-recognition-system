from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

class SimpleModel:
    """Simple model using SVM."""

    def __init__(self, kernel='rbf', C=1.0):
        self.model = SVC(kernel=kernel, C=C, random_state=42)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path):
        import joblib
        joblib.dump(self.model, path)

    def load(self, path):
        import joblib
        self.model = joblib.load(path)

class ComplexModel:
    """Complex model using 1D CNN."""

    def __init__(self, input_shape, num_classes, learning_rate=0.001):
        self.model = self._build_model(input_shape, num_classes, learning_rate)

    def _build_model(self, input_shape, num_classes, learning_rate):
        model = Sequential([
            Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
            MaxPooling1D(pool_size=2),
            Conv1D(128, kernel_size=3, activation='relu'),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=learning_rate),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def train(self, X_train, y_train, epochs=20, batch_size=32, validation_split=0.2):
        self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                       validation_split=validation_split, verbose=1)

    def predict(self, X):
        predictions = self.model.predict(X)
        return tf.argmax(predictions, axis=1).numpy()

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model = tf.keras.models.load_model(path)

if __name__ == "__main__":
    # Example usage
    from data_loader import load_data
    from preprocessing import preprocess_data

    X_train, X_test, y_train, y_test, _ = load_data(use_raw=True)
    X_train_feat, X_test_feat, y_train_win, y_test_win = preprocess_data(X_train, X_test, y_train, y_test)

    # Simple model
    simple_model = SimpleModel()
    simple_model.train(X_train_feat, y_train_win)
    acc_simple = (simple_model.predict(X_test_feat) == y_test_win).mean()
    print(f"Simple model accuracy: {acc_simple:.4f}")

    # Complex model (reshape for CNN)
    X_train_cnn = X_train[:len(y_train_win)]  # Assuming windowed
    X_test_cnn = X_test[:len(y_test_win)]
    complex_model = ComplexModel(input_shape=(128, 9), num_classes=6)
    complex_model.train(X_train_cnn, y_train_win)
    acc_complex = (complex_model.predict(X_test_cnn) == y_test_win).mean()
    print(f"Complex model accuracy: {acc_complex:.4f}")
