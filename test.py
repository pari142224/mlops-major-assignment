# test.py
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def load_model(filepath='savedmodel.pth'):
    """Load saved model"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file {filepath} not found!")
    
    print(f"Loading model from {filepath}...")
    model = joblib.load(filepath)
    print("Model loaded successfully!")
    return model

def load_test_data(filepath='test_data.pkl'):
    """Load test data"""
    if not os.path.exists(filepath):
        # If test data not saved, recreate it
        from sklearn.datasets import fetch_olivetti_faces
        from sklearn.model_selection import train_test_split
        
        print("Test data file not found. Recreating test split...")
        data = fetch_olivetti_faces(shuffle=True, random_state=42)
        X = data.data
        y = data.target
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
    else:
        print(f"Loading test data from {filepath}...")
        X_test, y_test = joblib.load(filepath)
    
    print(f"Test data loaded: {X_test.shape[0]} samples")
    return X_test, y_test

def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set"""
    print("\nEvaluating model on test set...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print("="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print(f"Test Accuracy (percentage): {test_accuracy*100:.2f}%")
    
    # Calculate per-class accuracy
    unique_classes = np.unique(y_test)
    print(f"\nNumber of classes: {len(unique_classes)}")
    print(f"Number of test samples: {len(y_test)}")
    print(f"Correctly classified: {np.sum(y_pred == y_test)}")
    print(f"Incorrectly classified: {np.sum(y_pred != y_test)}")
    
    return test_accuracy

def main():
    print("="*50)
    print("OLIVETTI FACES MODEL TESTING")
    print("="*50)
    
    try:
        # Load saved model
        model = load_model('savedmodel.pth')
        
        # Load test data
        X_test, y_test = load_test_data('test_data.pkl')
        
        # Evaluate model
        test_accuracy = evaluate_model(model, X_test, y_test)
        
        print("\n" + "="*50)
        print("Testing completed successfully!")
        print("="*50)
        
    except Exception as e:
        print(f"\nError during testing: {str(e)}")
        raise

if __name__ == "__main__":
    main()
