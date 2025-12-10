"""
Utility Module

This module contains utility functions for saving, loading,
and preprocessing data for the neural network.
"""

import pickle
import numpy as np
import os


def save_model(network, filepath='models/trained_model.pkl'):
    """
    Save the trained neural network to a file.
    
    This saves the network's architecture and learned parameters
    so it can be loaded and used later without retraining.
    
    Args:
        network: NeuralNetwork instance to save
        filepath (str): Path where to save the model
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save the model using pickle
    with open(filepath, 'wb') as f:
        pickle.dump(network, f)
    
    print(f"\nModel saved successfully to: {filepath}")


def load_model(filepath='models/trained_model.pkl'):
    """
    Load a trained neural network from a file.
    
    Args:
        filepath (str): Path to the saved model file
        
    Returns:
        NeuralNetwork: Loaded neural network instance
        
    Raises:
        FileNotFoundError: If the model file doesn't exist
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Model file not found: {filepath}\n"
            "Please train the model first using step3_train_model.py"
        )
    
    # Load the model using pickle
    with open(filepath, 'rb') as f:
        network = pickle.load(f)
    
    print(f"Model loaded successfully from: {filepath}")
    return network


def normalize_data(X, feature_range=(0, 1)):
    """
    Normalize input data to a specified range.
    
    Normalization helps neural networks train more effectively
    by keeping all input values in a similar scale.
    
    Args:
        X (numpy.ndarray): Data to normalize
        feature_range (tuple): Target range (min, max) for normalization
        
    Returns:
        tuple: (normalized_data, min_value, max_value)
            - normalized_data: The normalized array
            - min_value: Original minimum value (for denormalization)
            - max_value: Original maximum value (for denormalization)
    """
    min_val = X.min()
    max_val = X.max()
    
    # Avoid division by zero
    if max_val == min_val:
        return X, min_val, max_val
    
    # Normalize to [0, 1] first
    X_normalized = (X - min_val) / (max_val - min_val)
    
    # Scale to target range
    target_min, target_max = feature_range
    X_normalized = X_normalized * (target_max - target_min) + target_min
    
    return X_normalized, min_val, max_val


def denormalize_data(X_normalized, min_val, max_val, feature_range=(0, 1)):
    """
    Reverse the normalization to get original scale values.
    
    Args:
        X_normalized (numpy.ndarray): Normalized data
        min_val (float): Original minimum value
        max_val (float): Original maximum value
        feature_range (tuple): The range used during normalization
        
    Returns:
        numpy.ndarray: Denormalized data in original scale
    """
    # Avoid division by zero
    if max_val == min_val:
        return X_normalized
    
    target_min, target_max = feature_range
    
    # Reverse the scaling to [0, 1]
    X = (X_normalized - target_min) / (target_max - target_min)
    
    # Reverse normalization to original scale
    X = X * (max_val - min_val) + min_val
    
    return X


def create_batch_iterator(X, y, batch_size=32, shuffle=True):
    """
    Create an iterator that yields batches of data.
    
    Args:
        X (numpy.ndarray): Input data
        y (numpy.ndarray): Target values
        batch_size (int): Size of each batch
        shuffle (bool): Whether to shuffle data before creating batches
        
    Yields:
        tuple: (X_batch, y_batch) for each batch
    """
    num_samples = X.shape[0]
    indices = np.arange(num_samples)
    
    if shuffle:
        np.random.shuffle(indices)
    
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_indices = indices[start_idx:end_idx]
        
        yield X[batch_indices], y[batch_indices]


def get_model_info(network):
    """
    Get detailed information about the neural network.
    
    Args:
        network: NeuralNetwork instance
        
    Returns:
        dict: Dictionary containing model information
    """
    total_weights = sum(w.size for w in network.weights)
    total_biases = sum(b.size for b in network.biases)
    total_params = total_weights + total_biases
    
    info = {
        'architecture': network.layer_sizes,
        'num_layers': network.num_layers,
        'total_parameters': total_params,
        'total_weights': total_weights,
        'total_biases': total_biases,
        'layer_details': []
    }
    
    for i in range(network.num_layers - 1):
        layer_info = {
            'from_layer': i,
            'to_layer': i + 1,
            'weight_shape': network.weights[i].shape,
            'bias_shape': network.biases[i].shape,
            'num_parameters': network.weights[i].size + network.biases[i].size
        }
        info['layer_details'].append(layer_info)
    
    return info


def display_model_info(info):
    """
    Display model information in a formatted way.
    
    Args:
        info (dict): Model information from get_model_info
    """
    print("\nModel Information:")
    print("=" * 60)
    print(f"Architecture: {' -> '.join(map(str, info['architecture']))}")
    print(f"Total Layers: {info['num_layers']}")
    print(f"Total Parameters: {info['total_parameters']:,}")
    print(f"  - Weights: {info['total_weights']:,}")
    print(f"  - Biases: {info['total_biases']:,}")
    print()
    
    print("Layer Details:")
    print("-" * 60)
    for i, layer in enumerate(info['layer_details']):
        print(f"Connection {i}: Layer {layer['from_layer']} -> Layer {layer['to_layer']}")
        print(f"  Weight shape: {layer['weight_shape']}")
        print(f"  Bias shape: {layer['bias_shape']}")
        print(f"  Parameters: {layer['num_parameters']:,}")
        print()
    print("=" * 60)


def check_model_exists(filepath='models/trained_model.pkl'):
    """
    Check if a trained model file exists.
    
    Args:
        filepath (str): Path to check for the model file
        
    Returns:
        bool: True if file exists, False otherwise
    """
    return os.path.exists(filepath)


def get_file_size(filepath):
    """
    Get the size of a file in a human-readable format.
    
    Args:
        filepath (str): Path to the file
        
    Returns:
        str: File size as a formatted string
    """
    if not os.path.exists(filepath):
        return "File not found"
    
    size_bytes = os.path.getsize(filepath)
    
    # Convert to appropriate unit
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.2f} TB"


def parse_math_expression(expression):
    """
    Parse a simple math expression like "5 + 7" into numbers.
    
    Args:
        expression (str): Math expression string
        
    Returns:
        tuple: (num1, num2) or None if parsing fails
    """
    try:
        # Remove extra spaces
        expression = expression.strip()
        
        # Split by + sign
        parts = expression.split('+')
        
        if len(parts) != 2:
            return None
        
        # Convert to integers
        num1 = int(parts[0].strip())
        num2 = int(parts[1].strip())
        
        return (num1, num2)
    
    except (ValueError, AttributeError):
        return None


def format_prediction_result(num1, num2, prediction, true_sum=None):
    """
    Format a prediction result for display.
    
    Args:
        num1 (int): First number
        num2 (int): Second number
        prediction (float): Model's prediction
        true_sum (int, optional): True sum if known
        
    Returns:
        str: Formatted result string
    """
    result = f"{num1} + {num2} = {prediction:.2f}"
    
    if true_sum is not None:
        error = abs(prediction - true_sum)
        result += f" (True: {true_sum}, Error: {error:.2f})"
    
    return result
