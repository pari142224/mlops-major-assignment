# train.py
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def load_data():
    """Load Olivetti faces dataset"""
    print("Loading Olivetti faces dataset...")
    data = fetch_olivetti_faces(shuffle=True, random_state=42)
    X = data.data
    y = data.target
    print(f"Dataset loaded: {X.shape[0]} samples, {len(np.unique(y))} classes")
    return X, y

def split_data(X, y, test_size=0.3):
    """Split data into train and test sets"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Train DecisionTreeClassifier"""
    print("\nTraining DecisionTreeClassifier...")
    model = DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Calculate training accuracy
    train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"Training Accuracy: {train_acc:.4f}")
    
    return model

def save_model(model, filepath='savedmodel.pth'):
    """Save trained model using joblib"""
    print(f"\nSaving model to {filepath}...")
    joblib.dump(model, filepath)
    print(f"Model saved successfully!")
    
    # Verify file was created
    if os.path.exists(filepath):
        file_size = os.path.getsize(filepath) / 1024  # Size in KB
        print(f"Model file size: {file_size:.2f} KB")

def main():
    print("="*50)
    print("OLIVETTI FACES MODEL TRAINING")
    print("="*50)
    
    # Load data
    X, y = load_data()
    
    # Split data (70% train, 30% test)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Save model
    save_model(model, 'savedmodel.pth')
    
    # Also save test data for later use
    print("\nSaving test data for evaluation...")
    joblib.dump((X_test, y_test), 'test_data.pkl')
    
    print("\n" + "="*50)
    print("Training completed successfully!")
    print("="*50)

if __name__ == "__main__":
    main()
