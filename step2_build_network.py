"""
Step 2: Build the Neural Network

This script creates the neural network architecture and displays
its structure. You'll see how layers and neurons are organized.

The network architecture:
- Input Layer: 2 neurons (for the two numbers to add)
- Hidden Layer 1: 10 neurons (learn patterns)
- Hidden Layer 2: 10 neurons (deeper processing)
- Output Layer: 1 neuron (produces the sum)
"""

from neural_net.network import NeuralNetwork
from neural_net.utils import get_model_info, display_model_info


def main():
    """Build and display the neural network architecture."""
    
    print("\n" + "=" * 70)
    print("STEP 2: Building the Neural Network")
    print("=" * 70)
    
    print("\nWhat is a neural network?")
    print("-" * 70)
    print("A neural network is a computational model inspired by the brain.")
    print("It consists of layers of 'neurons' that process information.")
    print()
    print("Our network will have 4 layers:")
    print("  1. Input Layer (2 neurons) - receives the two numbers")
    print("  2. Hidden Layer 1 (10 neurons) - learns patterns")
    print("  3. Hidden Layer 2 (10 neurons) - deeper understanding")
    print("  4. Output Layer (1 neuron) - produces the sum")
    print()
    
    # Define network architecture
    layer_sizes = [2, 10, 10, 1]
    
    print("Creating neural network...")
    network = NeuralNetwork(layer_sizes)
    print("✓ Network created successfully!")
    
    # Display architecture
    print("\n" + network.get_architecture_summary())
    
    # Display detailed information
    info = get_model_info(network)
    display_model_info(info)
    
    # Explain neurons and connections
    print("\nUnderstanding the Numbers:")
    print("-" * 70)
    print("• Neurons: Individual processing units that receive inputs,")
    print("  apply mathematical operations, and produce outputs.")
    print()
    print("• Connections: Links between neurons from one layer to the next.")
    print("  Each connection has a 'weight' that determines its importance.")
    print()
    print("• Parameters: The weights and biases that the network will adjust")
    print("  during training to learn how to add numbers correctly.")
    print()
    print(f"Our network has {info['total_parameters']:,} parameters that will be")
    print("adjusted during training to make accurate predictions!")
    print()
    
    # Test with random prediction (before training)
    print("\nTesting Untrained Network:")
    print("-" * 70)
    print("Let's see what the network predicts BEFORE training...")
    print("(It will be very wrong because it hasn't learned yet!)")
    print()
    
    import numpy as np
    test_input = np.array([[5, 7]])  # Test: 5 + 7
    prediction = network.predict(test_input)[0, 0]
    
    print(f"Question: What is 5 + 7?")
    print(f"Correct Answer: 12")
    print(f"Untrained Network's Guess: {prediction:.2f}")
    print(f"Error: {abs(12 - prediction):.2f}")
    print()
    print("As you can see, the untrained network makes random guesses!")
    print("This is because the weights are initialized randomly.")
    print()
    
    # Explain what happens next
    print("What's Next?")
    print("-" * 70)
    print("Now that we have built the network, we need to train it.")
    print("Training means showing it thousands of examples so it can")
    print("learn the pattern of addition and make accurate predictions.")
    print()
    print("Run: python step3_train_model.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
