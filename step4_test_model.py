"""
Step 4: Test the Trained Model

Now that the model is trained, let's evaluate how well it performs
on test data it has never seen before. This shows whether the model
truly learned the pattern or just memorized the training data.

We'll calculate various metrics and show sample predictions.
"""

from neural_net.utils import load_model
from neural_net.data_generator import load_data, split_data
from neural_net.evaluator import (
    evaluate_model,
    show_sample_predictions,
    test_specific_cases,
    analyze_error_distribution,
    display_error_distribution
)
import os


def main():
    """Test and evaluate the trained model."""
    
    print("\n" + "=" * 70)
    print("STEP 4: Testing the Trained Model")
    print("=" * 70)
    
    print("\nWhat is testing?")
    print("-" * 70)
    print("Testing evaluates how well the model performs on NEW data")
    print("it has never seen during training. This tells us:")
    print("  • Did the model actually learn the pattern?")
    print("  • Or did it just memorize the training examples?")
    print()
    print("A good model performs well on both training AND test data.")
    print()
    
    # Check if model exists
    if not os.path.exists('models/trained_model.pkl'):
        print("⚠ Trained model not found!")
        print("Please run step3_train_model.py first to train the model.")
        return
    
    # Check if data exists
    if not os.path.exists('data/training_data.csv'):
        print("⚠ Training data not found!")
        print("Please run step1_understand_data.py first to generate the data.")
        return
    
    # Load the trained model
    print("Loading trained model...")
    network = load_model('models/trained_model.pkl')
    print()
    
    # Load and split data
    print("Loading test data...")
    X, y = load_data('data/training_data.csv')
    X_train, X_test, y_train, y_test = split_data(X, y, train_ratio=0.8)
    print(f"✓ Test set: {len(X_test)} examples")
    print()
    
    # Evaluate the model
    print("Evaluating model performance...")
    metrics = evaluate_model(network, X_test, y_test, verbose=True)
    
    # Show sample predictions
    print()
    input("Press Enter to see sample predictions...")
    show_sample_predictions(network, X_test, y_test, num_samples=20)
    
    # Test specific edge cases
    print()
    input("Press Enter to test specific cases...")
    
    specific_cases = [
        (0, 0, 0),
        (1, 1, 2),
        (10, 10, 20),
        (25, 75, 100),
        (100, 0, 100),
        (50, 50, 100),
        (33, 67, 100),
        (99, 99, 198),
        (1, 99, 100),
        (42, 58, 100)
    ]
    
    test_specific_cases(network, specific_cases)
    
    # Analyze error distribution
    print()
    input("Press Enter to see error distribution analysis...")
    
    distribution = analyze_error_distribution(network, X_test, y_test)
    display_error_distribution(distribution, len(X_test))
    
    # Interpretation of results
    print("\nInterpreting the Results:")
    print("=" * 70)
    
    accuracy = metrics['accuracy_0.5']
    if accuracy >= 95:
        print("🎉 EXCELLENT! Your model performs very well!")
        print(f"   With {accuracy:.1f}% accuracy (within 0.5), the model has")
        print("   successfully learned how to add numbers.")
    elif accuracy >= 85:
        print("👍 GOOD! Your model learned the pattern reasonably well.")
        print(f"   With {accuracy:.1f}% accuracy, there's still room for improvement.")
        print("   You could try training longer or adjusting the architecture.")
    elif accuracy >= 70:
        print("⚠ FAIR. The model learned something but not quite enough.")
        print(f"   With {accuracy:.1f}% accuracy, consider:")
        print("   - Training for more epochs")
        print("   - Adjusting the learning rate")
        print("   - Adding more neurons to hidden layers")
    else:
        print("❌ NEEDS IMPROVEMENT. The model didn't learn well.")
        print(f"   With only {accuracy:.1f}% accuracy, try:")
        print("   - Retraining (the initialization was unlucky)")
        print("   - Increasing the number of neurons")
        print("   - Training for more epochs")
    
    print()
    print("Remember: Neural networks are approximate learners!")
    print("For exact math, use a calculator. For patterns in messy data")
    print("(like images, text, etc.), neural networks excel!")
    print()
    
    # Explain what happens next
    print("What's Next?")
    print("-" * 70)
    print("Now that you've tested the model, you can use it interactively")
    print("to make predictions on any numbers you want!")
    print()
    print("Run: python step5_use_model.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
