"""
Evaluation Module

This module contains functions for evaluating the trained neural network
and displaying prediction results.
"""

import numpy as np


def evaluate_model(network, X_test, y_test, verbose=True):
    """
    Evaluate the model on test data and display results.
    
    Args:
        network: Trained NeuralNetwork instance
        X_test (numpy.ndarray): Test input data
        y_test (numpy.ndarray): Test target values
        verbose (bool): Whether to print evaluation results
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    # Make predictions
    predictions = network.predict(X_test)
    
    # Calculate errors
    errors = predictions - y_test
    abs_errors = np.abs(errors)
    squared_errors = errors ** 2
    
    # Calculate metrics
    metrics = {
        'mse': np.mean(squared_errors),
        'rmse': np.sqrt(np.mean(squared_errors)),
        'mae': np.mean(abs_errors),
        'max_error': np.max(abs_errors),
        'std_error': np.std(errors),
        'accuracy_0.5': _calculate_accuracy(predictions, y_test, tolerance=0.5),
        'accuracy_1.0': _calculate_accuracy(predictions, y_test, tolerance=1.0),
        'accuracy_2.0': _calculate_accuracy(predictions, y_test, tolerance=2.0),
        'accuracy_5.0': _calculate_accuracy(predictions, y_test, tolerance=5.0)
    }
    
    if verbose:
        display_evaluation_results(metrics, len(X_test))
    
    return metrics


def _calculate_accuracy(predictions, targets, tolerance=0.5):
    """
    Calculate accuracy within a given tolerance.
    
    Args:
        predictions (numpy.ndarray): Model predictions
        targets (numpy.ndarray): True target values
        tolerance (float): Maximum allowed error to count as correct
        
    Returns:
        float: Accuracy as a percentage (0-100)
    """
    errors = np.abs(predictions - targets)
    correct = np.sum(errors <= tolerance)
    accuracy = (correct / len(targets)) * 100
    return accuracy


def display_evaluation_results(metrics, num_samples):
    """
    Display evaluation results in a formatted way.
    
    Args:
        metrics (dict): Dictionary containing evaluation metrics
        num_samples (int): Number of test samples
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Test samples: {num_samples}")
    print()
    
    print("Error Metrics:")
    print("-" * 60)
    print(f"Mean Squared Error (MSE):      {metrics['mse']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['rmse']:.4f}")
    print(f"Mean Absolute Error (MAE):      {metrics['mae']:.4f}")
    print(f"Max Error:                      {metrics['max_error']:.4f}")
    print(f"Standard Deviation of Error:    {metrics['std_error']:.4f}")
    print()
    
    print("Accuracy Metrics (within tolerance):")
    print("-" * 60)
    print(f"Within 0.5: {metrics['accuracy_0.5']:.2f}%")
    print(f"Within 1.0: {metrics['accuracy_1.0']:.2f}%")
    print(f"Within 2.0: {metrics['accuracy_2.0']:.2f}%")
    print(f"Within 5.0: {metrics['accuracy_5.0']:.2f}%")
    print("=" * 60)


def show_sample_predictions(network, X_test, y_test, num_samples=10):
    """
    Show sample predictions compared to actual values.
    
    Args:
        network: Trained NeuralNetwork instance
        X_test (numpy.ndarray): Test input data
        y_test (numpy.ndarray): Test target values
        num_samples (int): Number of samples to display
    """
    predictions = network.predict(X_test)
    
    print("\nSample Predictions:")
    print("=" * 70)
    print(f"{'Num1':<8} {'Num2':<8} {'True Sum':<12} {'Predicted':<12} {'Error':<10}")
    print("-" * 70)
    
    for i in range(min(num_samples, len(X_test))):
        num1 = int(X_test[i, 0])
        num2 = int(X_test[i, 1])
        true_sum = float(y_test[i, 0])
        pred_sum = float(predictions[i, 0])
        error = abs(true_sum - pred_sum)
        
        print(f"{num1:<8} {num2:<8} {true_sum:<12.1f} {pred_sum:<12.2f} {error:<10.2f}")
    
    print("=" * 70)


def test_specific_cases(network, test_cases):
    """
    Test the model on specific cases and display results.
    
    Args:
        network: Trained NeuralNetwork instance
        test_cases (list): List of tuples (num1, num2, expected_sum)
    """
    print("\nTesting Specific Cases:")
    print("=" * 70)
    print(f"{'Problem':<20} {'Expected':<12} {'Predicted':<12} {'Error':<10}")
    print("-" * 70)
    
    for num1, num2, expected in test_cases:
        # Prepare input
        X = np.array([[num1, num2]])
        
        # Make prediction
        prediction = network.predict(X)[0, 0]
        error = abs(expected - prediction)
        
        problem = f"{num1} + {num2}"
        print(f"{problem:<20} {expected:<12.1f} {prediction:<12.2f} {error:<10.2f}")
    
    print("=" * 70)


def analyze_error_distribution(network, X_test, y_test):
    """
    Analyze the distribution of prediction errors.
    
    Args:
        network: Trained NeuralNetwork instance
        X_test (numpy.ndarray): Test input data
        y_test (numpy.ndarray): Test target values
        
    Returns:
        dict: Dictionary containing error distribution statistics
    """
    predictions = network.predict(X_test)
    errors = predictions - y_test
    abs_errors = np.abs(errors)
    
    # Calculate percentiles
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    error_percentiles = {p: np.percentile(abs_errors, p) for p in percentiles}
    
    # Count errors in different ranges
    error_ranges = {
        '0-0.5': np.sum(abs_errors <= 0.5),
        '0.5-1.0': np.sum((abs_errors > 0.5) & (abs_errors <= 1.0)),
        '1.0-2.0': np.sum((abs_errors > 1.0) & (abs_errors <= 2.0)),
        '2.0-5.0': np.sum((abs_errors > 2.0) & (abs_errors <= 5.0)),
        '>5.0': np.sum(abs_errors > 5.0)
    }
    
    distribution = {
        'percentiles': error_percentiles,
        'ranges': error_ranges,
        'min_error': np.min(abs_errors),
        'max_error': np.max(abs_errors),
        'mean_error': np.mean(abs_errors),
        'median_error': np.median(abs_errors)
    }
    
    return distribution


def display_error_distribution(distribution, total_samples):
    """
    Display error distribution statistics.
    
    Args:
        distribution (dict): Error distribution from analyze_error_distribution
        total_samples (int): Total number of test samples
    """
    print("\nError Distribution Analysis:")
    print("=" * 60)
    
    print("\nError Percentiles:")
    print("-" * 60)
    for percentile, value in distribution['percentiles'].items():
        print(f"{percentile}th percentile: {value:.4f}")
    
    print("\nError Range Distribution:")
    print("-" * 60)
    for range_name, count in distribution['ranges'].items():
        percentage = (count / total_samples) * 100
        print(f"{range_name:<12}: {count:>5} samples ({percentage:>5.1f}%)")
    
    print("\nSummary Statistics:")
    print("-" * 60)
    print(f"Minimum Error:  {distribution['min_error']:.4f}")
    print(f"Maximum Error:  {distribution['max_error']:.4f}")
    print(f"Mean Error:     {distribution['mean_error']:.4f}")
    print(f"Median Error:   {distribution['median_error']:.4f}")
    print("=" * 60)
