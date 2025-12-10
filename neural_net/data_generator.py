"""
Data Generation Module

This module handles the generation and loading of training data
for the neural network. It creates random addition problems
that the network will learn to solve.
"""

import numpy as np
import os


def generate_training_data(num_samples=10000, max_value=100, save_path='data/training_data.csv'):
    """
    Generate random addition problems for training.
    
    Creates pairs of numbers and their sums, which the neural network
    will learn to predict.
    
    Args:
        num_samples (int): Number of training examples to generate
        max_value (int): Maximum value for the numbers (numbers will be between 0 and max_value)
        save_path (str): Path where to save the generated data
        
    Returns:
        tuple: (X, y) where X is input data and y is target values
            - X: numpy array of shape (num_samples, 2) containing pairs of numbers
            - y: numpy array of shape (num_samples, 1) containing their sums
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate random numbers
    num1 = np.random.randint(0, max_value + 1, size=(num_samples, 1))
    num2 = np.random.randint(0, max_value + 1, size=(num_samples, 1))
    
    # Calculate the sum (target values)
    sums = num1 + num2
    
    # Combine inputs into X
    X = np.hstack([num1, num2])
    y = sums
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save to CSV file
    data = np.hstack([X, y])
    np.savetxt(save_path, data, delimiter=',', 
               header='number1,number2,sum', comments='', fmt='%d')
    
    return X, y


def load_data(file_path='data/training_data.csv'):
    """
    Load training data from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file containing the data
        
    Returns:
        tuple: (X, y) where X is input data and y is target values
            - X: numpy array of shape (num_samples, 2)
            - y: numpy array of shape (num_samples, 1)
    """
    # Load data from CSV
    data = np.loadtxt(file_path, delimiter=',', skiprows=1)
    
    # Split into inputs and targets
    X = data[:, :2]  # First two columns are inputs
    y = data[:, 2:3]  # Third column is target
    
    return X, y


def split_data(X, y, train_ratio=0.8):
    """
    Split data into training and testing sets.
    
    Args:
        X (numpy.ndarray): Input data
        y (numpy.ndarray): Target values
        train_ratio (float): Proportion of data to use for training (0.0 to 1.0)
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Calculate split index
    num_samples = X.shape[0]
    split_idx = int(num_samples * train_ratio)
    
    # Shuffle data
    indices = np.random.permutation(num_samples)
    
    # Split data
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test


def get_data_statistics(X, y):
    """
    Calculate and return statistics about the dataset.
    
    Args:
        X (numpy.ndarray): Input data
        y (numpy.ndarray): Target values
        
    Returns:
        dict: Dictionary containing various statistics
    """
    stats = {
        'num_samples': X.shape[0],
        'num_features': X.shape[1],
        'input_min': X.min(),
        'input_max': X.max(),
        'input_mean': X.mean(),
        'output_min': y.min(),
        'output_max': y.max(),
        'output_mean': y.mean()
    }
    
    return stats


def display_sample_data(X, y, num_samples=10):
    """
    Display sample data in a formatted way.
    
    Args:
        X (numpy.ndarray): Input data
        y (numpy.ndarray): Target values
        num_samples (int): Number of samples to display
    """
    print("\nSample Training Data:")
    print("=" * 40)
    print(f"{'Number 1':<12} {'Number 2':<12} {'Sum':<12}")
    print("-" * 40)
    
    for i in range(min(num_samples, X.shape[0])):
        num1 = int(X[i, 0])
        num2 = int(X[i, 1])
        sum_val = int(y[i, 0])
        print(f"{num1:<12} {num2:<12} {sum_val:<12}")
    
    print("=" * 40)
