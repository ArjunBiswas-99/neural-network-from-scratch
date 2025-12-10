"""
Neural Network Implementation

This module contains the core NeuralNetwork class that implements
a feedforward neural network from scratch using only NumPy.
"""

import numpy as np


class NeuralNetwork:
    """
    A simple feedforward neural network with configurable architecture.
    
    This network uses:
    - ReLU activation for hidden layers
    - Linear activation for output layer
    - Mean Squared Error loss function
    """
    
    def __init__(self, layer_sizes):
        """
        Initialize the neural network with given layer sizes.
        
        Args:
            layer_sizes (list): List of integers representing the number of neurons
                              in each layer. Example: [2, 10, 10, 1] creates a network
                              with 2 input neurons, two hidden layers of 10 neurons each,
                              and 1 output neuron.
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.weights = []
        self.biases = []
        
        # Initialize weights and biases for each layer connection
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        """
        Initialize weights and biases with small random values.
        
        Uses He initialization for better training with ReLU activation.
        Weights are initialized from a normal distribution scaled by sqrt(2/n)
        where n is the number of input neurons to the layer.
        """
        np.random.seed(42)  # For reproducibility during learning
        
        for i in range(self.num_layers - 1):
            # He initialization: scale by sqrt(2 / number of inputs)
            weight = np.random.randn(self.layer_sizes[i], self.layer_sizes[i + 1]) * np.sqrt(2.0 / self.layer_sizes[i])
            bias = np.zeros((1, self.layer_sizes[i + 1]))
            
            self.weights.append(weight)
            self.biases.append(bias)
    
    def _relu(self, z):
        """
        ReLU (Rectified Linear Unit) activation function.
        
        Args:
            z (numpy.ndarray): Input values
            
        Returns:
            numpy.ndarray: Output where negative values are set to 0
        """
        return np.maximum(0, z)
    
    def _relu_derivative(self, z):
        """
        Derivative of ReLU activation function.
        
        Args:
            z (numpy.ndarray): Input values
            
        Returns:
            numpy.ndarray: 1 for positive values, 0 for negative values
        """
        return (z > 0).astype(float)
    
    def _forward_propagation(self, X):
        """
        Perform forward propagation through the network.
        
        This method computes the output of the network for given inputs
        by passing the data through each layer sequentially.
        
        Args:
            X (numpy.ndarray): Input data of shape (batch_size, input_features)
            
        Returns:
            tuple: (activations, z_values)
                - activations: List of activation outputs for each layer
                - z_values: List of pre-activation values for each layer
        """
        activations = [X]  # Store activations for each layer (starts with input)
        z_values = []      # Store pre-activation values for backpropagation
        
        current_activation = X
        
        # Pass through each layer
        for i in range(self.num_layers - 1):
            # Calculate pre-activation: z = X * W + b
            z = np.dot(current_activation, self.weights[i]) + self.biases[i]
            z_values.append(z)
            
            # Apply activation function
            if i < self.num_layers - 2:
                # Hidden layers: use ReLU
                current_activation = self._relu(z)
            else:
                # Output layer: use linear activation (no transformation)
                current_activation = z
            
            activations.append(current_activation)
        
        return activations, z_values
    
    def predict(self, X):
        """
        Make predictions for given input data.
        
        Args:
            X (numpy.ndarray): Input data of shape (batch_size, input_features)
            
        Returns:
            numpy.ndarray: Predictions of shape (batch_size, output_features)
        """
        activations, _ = self._forward_propagation(X)
        return activations[-1]  # Return the output layer activation
    
    def _backward_propagation(self, X, y, activations, z_values, learning_rate):
        """
        Perform backpropagation to update weights and biases.
        
        This method calculates how much each weight contributed to the error
        and updates them to reduce the error in future predictions.
        
        Args:
            X (numpy.ndarray): Input data
            y (numpy.ndarray): True target values
            activations (list): Activations from forward propagation
            z_values (list): Pre-activation values from forward propagation
            learning_rate (float): Step size for weight updates
        """
        batch_size = X.shape[0]
        
        # Calculate output layer error (derivative of MSE loss)
        # For output layer with linear activation: dL/dz = prediction - target
        output_error = activations[-1] - y
        
        # Initialize list to store errors for each layer
        errors = [output_error]
        
        # Backpropagate error through hidden layers
        for i in range(self.num_layers - 2, 0, -1):
            # Calculate error for previous layer
            error = np.dot(errors[0], self.weights[i].T)
            
            # Apply derivative of ReLU activation
            error = error * self._relu_derivative(z_values[i - 1])
            
            # Insert at beginning to maintain order
            errors.insert(0, error)
        
        # Update weights and biases for each layer
        for i in range(self.num_layers - 1):
            # Calculate gradients
            weight_gradient = np.dot(activations[i].T, errors[i]) / batch_size
            bias_gradient = np.sum(errors[i], axis=0, keepdims=True) / batch_size
            
            # Update parameters using gradient descent
            self.weights[i] -= learning_rate * weight_gradient
            self.biases[i] -= learning_rate * bias_gradient
    
    def train_step(self, X, y, learning_rate=0.01):
        """
        Perform one training step (forward pass + backward pass).
        
        Args:
            X (numpy.ndarray): Input data
            y (numpy.ndarray): Target values
            learning_rate (float): Learning rate for gradient descent
            
        Returns:
            float: Loss value for this training step
        """
        # Forward propagation
        activations, z_values = self._forward_propagation(X)
        
        # Calculate loss (Mean Squared Error)
        predictions = activations[-1]
        loss = np.mean((predictions - y) ** 2)
        
        # Backward propagation (update weights and biases)
        self._backward_propagation(X, y, activations, z_values, learning_rate)
        
        return loss
    
    def get_architecture_summary(self):
        """
        Get a string summary of the network architecture.
        
        Returns:
            str: A formatted string describing the network structure
        """
        summary = "Neural Network Architecture:\n"
        summary += "=" * 50 + "\n"
        
        for i, size in enumerate(self.layer_sizes):
            if i == 0:
                layer_type = "Input Layer"
            elif i == self.num_layers - 1:
                layer_type = "Output Layer"
            else:
                layer_type = f"Hidden Layer {i}"
            
            summary += f"{layer_type}: {size} neurons\n"
            
            # Show connection info
            if i < self.num_layers - 1:
                num_connections = self.layer_sizes[i] * self.layer_sizes[i + 1]
                summary += f"  → {num_connections} connections to next layer\n"
        
        # Calculate total parameters
        total_params = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        summary += "=" * 50 + "\n"
        summary += f"Total Parameters: {total_params}\n"
        
        return summary
