"""
Step 3: Train the Neural Network

This is the most important step! Here, the neural network learns
from thousands of examples to understand how addition works.

Training process:
1. Show the network examples (inputs and correct outputs)
2. Network makes predictions
3. Calculate how wrong the predictions are (loss)
4. Adjust the network's weights to reduce the error
5. Repeat many times until accurate

You'll watch the network improve over time!
"""

from neural_net.network import NeuralNetwork
from neural_net.data_generator import load_data, split_data
from neural_net.trainer import train_network, display_training_summary
from neural_net.utils import save_model
import os


def main():
    """Train the neural network and save the trained model."""
    
    print("\n" + "=" * 70)
    print("STEP 3: Training the Neural Network")
    print("=" * 70)
    
    print("\nWhat is training?")
    print("-" * 70)
    print("Training is the process where the network learns from examples.")
    print("Think of it like studying for an exam:")
    print("  • Show the network a problem: 5 + 7")
    print("  • It guesses: 13.5")
    print("  • We tell it the correct answer: 12")
    print("  • It adjusts its 'knowledge' (weights) to do better next time")
    print()
    print("After seeing thousands of examples, it learns the pattern!")
    print()
    
    # Check if data exists
    if not os.path.exists('data/training_data.csv'):
        print("⚠ Training data not found!")
        print("Please run step1_understand_data.py first to generate the data.")
        return
    
    # Load data
    print("Loading training data...")
    X, y = load_data('data/training_data.csv')
    print(f"✓ Loaded {len(X)} examples")
    
    # Split into training and validation sets
    print("Splitting data into training (80%) and validation (20%) sets...")
    X_train, X_val, y_train, y_val = split_data(X, y, train_ratio=0.8)
    print(f"✓ Training set: {len(X_train)} examples")
    print(f"✓ Validation set: {len(X_val)} examples")
    print()
    
    # Create network
    print("Creating neural network...")
    layer_sizes = [2, 10, 10, 1]
    network = NeuralNetwork(layer_sizes)
    print("✓ Network created")
    print()
    
    # Training parameters
    epochs = 100
    learning_rate = 0.01
    batch_size = 32
    
    print("Training Configuration:")
    print("-" * 70)
    print(f"Epochs: {epochs}")
    print(f"  (How many times to go through all training data)")
    print(f"Learning Rate: {learning_rate}")
    print(f"  (How big of adjustments to make to weights)")
    print(f"Batch Size: {batch_size}")
    print(f"  (How many examples to process before updating weights)")
    print()
    
    input("Press Enter to start training...")
    print()
    
    # Train the network
    history = train_network(
        network=network,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        verbose=True
    )
    
    # Display training summary
    display_training_summary(history)
    
    # Test the trained network
    print("\nTesting the Trained Network:")
    print("-" * 70)
    print("Let's see how well it learned!")
    print()
    
    import numpy as np
    test_cases = [
        (5, 7, 12),
        (15, 23, 38),
        (50, 50, 100),
        (3, 8, 11),
        (99, 1, 100)
    ]
    
    for num1, num2, expected in test_cases:
        test_input = np.array([[num1, num2]])
        prediction = network.predict(test_input)[0, 0]
        error = abs(expected - prediction)
        
        print(f"{num1} + {num2} = {expected}")
        print(f"  Network predicts: {prediction:.2f}")
        print(f"  Error: {error:.2f}")
        print()
    
    # Save the trained model
    print("Saving trained model...")
    save_model(network, 'models/trained_model.pkl')
    
    # Show file size
    from neural_net.utils import get_file_size
    model_size = get_file_size('models/trained_model.pkl')
    print(f"Model size: {model_size}")
    print()
    
    # Explain what was saved
    print("What was saved?")
    print("-" * 70)
    print("The trained model file contains:")
    print("  • Network architecture (layer sizes)")
    print("  • All learned weights (the 'knowledge')")
    print("  • All learned biases")
    print()
    print("You can now load this model anytime to make predictions")
    print("without having to retrain it!")
    print()
    
    # Explain what happens next
    print("What's Next?")
    print("-" * 70)
    print("Now that the model is trained, let's evaluate its performance")
    print("on test data it has never seen before.")
    print()
    print("Run: python step4_test_model.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
