"""
Step 1: Understand the Training Data

This script generates and displays sample training data to help you
understand what the neural network will learn from.

The data consists of random addition problems:
- Two numbers (inputs)
- Their sum (target output)

Run this script to see examples and statistics about the training data.
"""

from neural_net.data_generator import (
    generate_training_data, 
    get_data_statistics,
    display_sample_data
)


def main():
    """Generate and display training data information."""
    
    print("\n" + "=" * 70)
    print("STEP 1: Understanding the Training Data")
    print("=" * 70)
    
    print("\nWhat is training data?")
    print("-" * 70)
    print("Training data is a collection of examples that we use to teach")
    print("the neural network. Each example consists of:")
    print("  - Input: Two numbers to add")
    print("  - Output: The correct sum")
    print()
    print("The network will study these examples and learn the pattern")
    print("of addition, so it can predict sums for new numbers it hasn't seen.")
    print()
    
    # Generate training data
    print("Generating 10,000 random addition problems...")
    X, y = generate_training_data(num_samples=10000, max_value=100)
    print(f"✓ Generated {len(X)} training examples")
    print(f"✓ Saved to: data/training_data.csv")
    
    # Display sample data
    display_sample_data(X, y, num_samples=15)
    
    # Show statistics
    stats = get_data_statistics(X, y)
    
    print("\nDataset Statistics:")
    print("=" * 70)
    print(f"Total examples: {stats['num_samples']:,}")
    print(f"Input features: {stats['num_features']}")
    print()
    print("Input Range:")
    print(f"  Minimum: {stats['input_min']}")
    print(f"  Maximum: {stats['input_max']}")
    print(f"  Average: {stats['input_mean']:.2f}")
    print()
    print("Output Range (Sums):")
    print(f"  Minimum: {stats['output_min']}")
    print(f"  Maximum: {stats['output_max']}")
    print(f"  Average: {stats['output_mean']:.2f}")
    print("=" * 70)
    
    # Explain what happens next
    print("\nWhat's Next?")
    print("-" * 70)
    print("Now that you understand the data, the next step is to build")
    print("the neural network architecture that will learn from this data.")
    print()
    print("Run: python step2_build_network.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
