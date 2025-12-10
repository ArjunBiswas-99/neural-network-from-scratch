"""
Step 5: Use Your Model Interactively

This is where you get to play with your trained model!
Ask it to solve any addition problems and see how well it does.

This demonstrates how AI models are used in practice:
1. Train once (step 3)
2. Save the model
3. Load and use it anytime without retraining
"""

from neural_net.utils import load_model, parse_math_expression, format_prediction_result
import numpy as np
import os


def main():
    """Interactive session with the trained model."""
    
    print("\n" + "=" * 70)
    print("STEP 5: Use Your Model Interactively")
    print("=" * 70)
    
    print("\nCongratulations! 🎉")
    print("-" * 70)
    print("You've successfully:")
    print("  ✓ Generated training data")
    print("  ✓ Built a neural network from scratch")
    print("  ✓ Trained it to learn addition")
    print("  ✓ Tested its performance")
    print()
    print("Now let's use your AI model to solve addition problems!")
    print()
    
    # Check if model exists
    if not os.path.exists('models/trained_model.pkl'):
        print("⚠ Trained model not found!")
        print("Please run step3_train_model.py first to train the model.")
        return
    
    # Load the trained model
    print("Loading your trained model...")
    network = load_model('models/trained_model.pkl')
    print()
    
    print("=" * 70)
    print("INTERACTIVE MODE")
    print("=" * 70)
    print()
    print("Instructions:")
    print("  • Type an addition problem (e.g., '5 + 7')")
    print("  • The model will predict the answer")
    print("  • Type 'quit' or 'exit' to stop")
    print("  • Type 'info' to see model information")
    print()
    print("-" * 70)
    
    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = input("\nYour problem: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using the neural network!")
                print("You now understand how AI models are built and trained from scratch!")
                break
            
            # Check for info command
            if user_input.lower() == 'info':
                print("\n" + network.get_architecture_summary())
                continue
            
            # Parse the math expression
            result = parse_math_expression(user_input)
            
            if result is None:
                print("⚠ Invalid format! Please use format: number + number")
                print("Example: 15 + 23")
                continue
            
            num1, num2 = result
            
            # Validate input range
            if num1 < 0 or num2 < 0:
                print("⚠ Please use non-negative numbers (0 or greater)")
                continue
            
            if num1 > 100 or num2 > 100:
                print("⚠ Warning: Model was trained on numbers 0-100")
                print("   Predictions outside this range may be less accurate")
            
            # Make prediction
            X = np.array([[num1, num2]])
            prediction = network.predict(X)[0, 0]
            true_sum = num1 + num2
            error = abs(prediction - true_sum)
            
            # Display result
            print()
            print("=" * 70)
            print(f"Problem:           {num1} + {num2}")
            print(f"AI Prediction:     {prediction:.2f}")
            print(f"Actual Answer:     {true_sum}")
            print(f"Error:             {error:.2f}")
            
            # Provide feedback on accuracy
            if error < 0.5:
                print("Accuracy:          ⭐⭐⭐ Excellent!")
            elif error < 1.0:
                print("Accuracy:          ⭐⭐ Very Good")
            elif error < 2.0:
                print("Accuracy:          ⭐ Good")
            else:
                print("Accuracy:          Needs improvement")
            
            print("=" * 70)
        
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n⚠ Error: {e}")
            print("Please try again.")
    
    # Final message
    print("\n" + "=" * 70)
    print("LEARNING JOURNEY COMPLETE!")
    print("=" * 70)
    print()
    print("You've learned:")
    print("  • What neural networks are and how they work")
    print("  • How to build a network from scratch (no frameworks!)")
    print("  • How training works (forward & backward propagation)")
    print("  • How to evaluate model performance")
    print("  • How to save and load trained models")
    print()
    print("Next Steps:")
    print("  • Read BEGINNER_GUIDE.md for deeper understanding")
    print("  • Modify the code to learn other operations (-, ×, ÷)")
    print("  • Try different network architectures")
    print("  • Experiment with hyperparameters")
    print("  • Build more complex AI projects!")
    print()
    print("Resources:")
    print("  • All code is heavily commented - read through it!")
    print("  • Experiment: change values and see what happens")
    print("  • Study the math behind backpropagation")
    print("  • Learn about other neural network architectures")
    print()
    print("Remember: This is a REAL neural network, built from scratch!")
    print("The same principles power ChatGPT, image generators, and more.")
    print()
    print("Happy Learning! 🚀🧠")
    print("=" * 70)


if __name__ == "__main__":
    main()
