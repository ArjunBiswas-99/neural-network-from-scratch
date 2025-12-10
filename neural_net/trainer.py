"""
Training Module

This module contains functions for training the neural network,
including the main training loop and progress tracking.
"""

import numpy as np
import time


def train_network(network, X_train, y_train, X_val=None, y_val=None, 
                 epochs=100, learning_rate=0.01, batch_size=32, verbose=True):
    """
    Train the neural network on the provided data.
    
    This function implements the main training loop, where the network
    repeatedly processes the training data, calculates errors, and updates
    its weights to improve predictions.
    
    Args:
        network: NeuralNetwork instance to train
        X_train (numpy.ndarray): Training input data
        y_train (numpy.ndarray): Training target values
        X_val (numpy.ndarray, optional): Validation input data
        y_val (numpy.ndarray, optional): Validation target values
        epochs (int): Number of times to iterate through the entire dataset
        learning_rate (float): Step size for weight updates
        batch_size (int): Number of samples to process before updating weights
        verbose (bool): Whether to print training progress
        
    Returns:
        dict: Training history containing losses and accuracies for each epoch
    """
    num_samples = X_train.shape[0]
    num_batches = int(np.ceil(num_samples / batch_size))
    
    # Initialize history tracking
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    if verbose:
        print("\nStarting Training...")
        print("=" * 60)
        print(f"Total samples: {num_samples}")
        print(f"Batch size: {batch_size}")
        print(f"Batches per epoch: {num_batches}")
        print(f"Learning rate: {learning_rate}")
        print(f"Epochs: {epochs}")
        print("=" * 60)
    
    start_time = time.time()
    
    # Training loop
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Shuffle training data at the start of each epoch
        indices = np.random.permutation(num_samples)
        X_train_shuffled = X_train[indices]
        y_train_shuffled = y_train[indices]
        
        epoch_losses = []
        
        # Process data in batches
        for batch in range(num_batches):
            # Get batch data
            start_idx = batch * batch_size
            end_idx = min((batch + 1) * batch_size, num_samples)
            
            X_batch = X_train_shuffled[start_idx:end_idx]
            y_batch = y_train_shuffled[start_idx:end_idx]
            
            # Train on this batch
            loss = network.train_step(X_batch, y_batch, learning_rate)
            epoch_losses.append(loss)
        
        # Calculate average loss for this epoch
        avg_loss = np.mean(epoch_losses)
        history['train_loss'].append(avg_loss)
        
        # Calculate training accuracy
        train_acc = calculate_accuracy(network, X_train, y_train)
        history['train_accuracy'].append(train_acc)
        
        # Calculate validation metrics if validation data is provided
        if X_val is not None and y_val is not None:
            val_predictions = network.predict(X_val)
            val_loss = np.mean((val_predictions - y_val) ** 2)
            val_acc = calculate_accuracy(network, X_val, y_val)
            
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_acc)
        
        # Print progress
        if verbose:
            epoch_time = time.time() - epoch_start_time
            
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
                status = f"Epoch {epoch + 1}/{epochs} - "
                status += f"Loss: {avg_loss:.4f} - "
                status += f"Accuracy: {train_acc:.2f}%"
                
                if X_val is not None:
                    status += f" - Val Loss: {val_loss:.4f} - "
                    status += f"Val Accuracy: {val_acc:.2f}%"
                
                status += f" - Time: {epoch_time:.2f}s"
                print(status)
    
    total_time = time.time() - start_time
    
    if verbose:
        print("=" * 60)
        print(f"Training completed in {total_time:.2f} seconds")
        print(f"Final training accuracy: {history['train_accuracy'][-1]:.2f}%")
        if X_val is not None:
            print(f"Final validation accuracy: {history['val_accuracy'][-1]:.2f}%")
        print("=" * 60)
    
    return history


def calculate_accuracy(network, X, y, tolerance=0.5):
    """
    Calculate the accuracy of the network's predictions.
    
    A prediction is considered correct if it's within the tolerance
    of the true value.
    
    Args:
        network: NeuralNetwork instance
        X (numpy.ndarray): Input data
        y (numpy.ndarray): True target values
        tolerance (float): How close the prediction needs to be to count as correct
        
    Returns:
        float: Accuracy as a percentage (0-100)
    """
    predictions = network.predict(X)
    
    # Calculate how many predictions are within tolerance
    errors = np.abs(predictions - y)
    correct = np.sum(errors <= tolerance)
    
    accuracy = (correct / len(y)) * 100
    return accuracy


def calculate_metrics(network, X, y):
    """
    Calculate various performance metrics for the network.
    
    Args:
        network: NeuralNetwork instance
        X (numpy.ndarray): Input data
        y (numpy.ndarray): True target values
        
    Returns:
        dict: Dictionary containing various metrics
    """
    predictions = network.predict(X)
    
    # Calculate errors
    errors = predictions - y
    abs_errors = np.abs(errors)
    squared_errors = errors ** 2
    
    metrics = {
        'mse': np.mean(squared_errors),
        'rmse': np.sqrt(np.mean(squared_errors)),
        'mae': np.mean(abs_errors),
        'max_error': np.max(abs_errors),
        'min_error': np.min(abs_errors),
        'accuracy_0.5': calculate_accuracy(network, X, y, tolerance=0.5),
        'accuracy_1.0': calculate_accuracy(network, X, y, tolerance=1.0),
        'accuracy_2.0': calculate_accuracy(network, X, y, tolerance=2.0)
    }
    
    return metrics


def display_training_summary(history):
    """
    Display a summary of the training results.
    
    Args:
        history (dict): Training history from train_network function
    """
    print("\nTraining Summary:")
    print("=" * 60)
    
    # Initial vs Final Loss
    initial_loss = history['train_loss'][0]
    final_loss = history['train_loss'][-1]
    loss_improvement = ((initial_loss - final_loss) / initial_loss) * 100
    
    print(f"Initial Loss: {initial_loss:.4f}")
    print(f"Final Loss: {final_loss:.4f}")
    print(f"Loss Improvement: {loss_improvement:.2f}%")
    print()
    
    # Initial vs Final Accuracy
    initial_acc = history['train_accuracy'][0]
    final_acc = history['train_accuracy'][-1]
    acc_improvement = final_acc - initial_acc
    
    print(f"Initial Accuracy: {initial_acc:.2f}%")
    print(f"Final Accuracy: {final_acc:.2f}%")
    print(f"Accuracy Improvement: {acc_improvement:.2f} percentage points")
    
    # Validation metrics if available
    if history['val_loss']:
        print()
        print("Validation Performance:")
        final_val_loss = history['val_loss'][-1]
        final_val_acc = history['val_accuracy'][-1]
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation Accuracy: {final_val_acc:.2f}%")
    
    print("=" * 60)
