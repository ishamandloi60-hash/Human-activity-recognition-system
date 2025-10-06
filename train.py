from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import SimpleModel

def train_simple_model():
    X_train, X_test, y_train, y_test, _ = load_data(use_raw=True)
    X_train_feat, X_test_feat, y_train_win, y_test_win = preprocess_data(X_train, X_test, y_train, y_test)

    model = SimpleModel()
    model.train(X_train_feat, y_train_win)
    model.save('models/simple_model.pkl')

    acc = (model.predict(X_test_feat) == y_test_win).mean()
    print(f"Simple model accuracy: {acc:.4f}")

if __name__ == "__main__":
    train_simple_model()
