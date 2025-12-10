# Neural Network From Scratch

A beginner-friendly project that teaches you how to build and train a neural network from scratch using only NumPy. This project demonstrates how AI models learn by training a network to perform mathematical addition.

## Quick Start - How to Run

### Prerequisites
- Python 3.8 or higher
- Basic understanding of terminal/command line

### Installation

1. **Navigate to the project directory:**
```bash
cd neural-network-from-scratch
```

2. **Install required dependencies:**
```bash
pip3 install -r requirements.txt
```

### Running the Project (Step-by-Step)

**Step 1: Understand the Training Data**
```bash
python step1_understand_data.py
```
This will show you examples of the training data and explain what the network will learn.

**Step 2: Build the Neural Network**
```bash
python step2_build_network.py
```
This creates the neural network architecture and shows you its structure.

**Step 3: Train the Model**
```bash
python step3_train_model.py
```
This trains the network on 10,000 math problems. You'll see the accuracy improve over time (takes 2-5 minutes).

**Step 4: Test the Model**
```bash
python step4_test_model.py
```
This evaluates how well your trained model performs on new, unseen problems.

**Step 5: Use Your Model Interactively**
```bash
python step5_use_model.py
```
Ask your trained model to solve math problems! Type addition problems like "15 + 23" and see the predictions.

---

## What You'll Learn

### Core Concepts
- **Neural Networks**: How artificial neurons connect and process information
- **Forward Propagation**: How networks make predictions
- **Backpropagation**: How networks learn from mistakes
- **Training Process**: How models improve over time with examples
- **Model Persistence**: How to save and load trained models

### Technical Skills
- Building neural networks without frameworks (pure NumPy)
- Implementing activation functions (sigmoid, ReLU)
- Creating training loops with gradient descent
- Evaluating model performance
- Data preprocessing and normalization

---

## Project Structure

```
neural-network-from-scratch/
├── README.md                    # This file - project overview and instructions
├── BEGINNER_GUIDE.md           # Detailed explanations of AI concepts
├── requirements.txt            # Python dependencies
│
├── step1_understand_data.py    # Shows example training data
├── step2_build_network.py      # Builds the neural network
├── step3_train_model.py        # Trains the model
├── step4_test_model.py         # Tests model accuracy
├── step5_use_model.py          # Interactive prediction tool
│
├── data/
│   └── training_data.csv       # Generated training dataset (10,000 examples)
│
├── models/
│   └── trained_model.pkl       # Your trained AI model (created after step 3)
│
└── neural_net/                 # Core implementation modules
    ├── __init__.py
    ├── network.py              # Neural network class
    ├── data_generator.py       # Training data generation
    ├── trainer.py              # Training logic
    ├── evaluator.py            # Model evaluation
    └── utils.py                # Helper functions
```

---

## Understanding the Code

### The Neural Network Architecture

Our network has 4 layers:
```
Input Layer:  2 neurons (two numbers to add: a, b)
      ↓
Hidden Layer 1: 10 neurons (learns patterns)
      ↓
Hidden Layer 2: 10 neurons (deeper processing)
      ↓
Output Layer: 1 neuron (the sum: a + b)
```

### The Training Process

1. **Generate Data**: Create 10,000 random addition problems
2. **Forward Pass**: Network makes a prediction
3. **Calculate Error**: Compare prediction to correct answer
4. **Backward Pass**: Adjust weights to reduce error
5. **Repeat**: Do this many times (epochs) until accurate

### Key Files Explained

- **`neural_net/network.py`**: The brain of the operation - implements the neural network with layers, neurons, and learning algorithms
- **`neural_net/data_generator.py`**: Creates training examples (math problems with answers)
- **`neural_net/trainer.py`**: Handles the training loop and optimization
- **`neural_net/evaluator.py`**: Tests how well the model learned
- **`neural_net/utils.py`**: Helper functions for saving/loading and data preprocessing

---

## What Happens During Training?

When you run `step3_train_model.py`, you'll see output like:

```
Epoch 1/100 - Loss: 1234.56 - Accuracy: 12.3%
Epoch 10/100 - Loss: 456.78 - Accuracy: 45.6%
Epoch 50/100 - Loss: 89.12 - Accuracy: 89.1%
Epoch 100/100 - Loss: 12.34 - Accuracy: 95.7%
```

- **Epoch**: One complete pass through all training data
- **Loss**: How wrong the predictions are (lower is better)
- **Accuracy**: Percentage of correct predictions (higher is better)

You'll watch the model get smarter over time!

---

## FAQs

**Q: Is this real AI/machine learning?**
A: Yes! This is a genuine neural network that learns from data, just like the AI systems used in production.

**Q: Why does it only do addition?**
A: To keep things simple for learning. Once you understand this, you can extend it to more complex tasks.

**Q: Can I use this for other math operations?**
A: Absolutely! You can modify the data generator to create subtraction, multiplication, or other problems.

**Q: Why not use TensorFlow or PyTorch?**
A: Building from scratch helps you understand what's happening under the hood. Frameworks are great, but knowing the fundamentals is important.

**Q: What if the model doesn't reach 95% accuracy?**
A: That's normal! Neural networks can vary. Factors include random weight initialization and data shuffling. Try running training again.

**Q: Can this model run in Ollama?**
A: No, this is a simple feedforward network. Ollama runs large language models (transformers) which are much more complex. However, the learning principles are the same!

---

## Next Steps

After completing this project, you can:

1. **Experiment**: Modify the network architecture (add more layers, change neuron counts)
2. **Extend**: Add support for subtraction, multiplication, division
3. **Visualize**: Create plots showing training progress
4. **Learn More**: Study backpropagation mathematics in detail
5. **Advanced**: Build a simple transformer model (the architecture used by ChatGPT)

---

## Troubleshooting

**Problem**: `ModuleNotFoundError: No module named 'numpy'`
**Solution**: Run `pip install -r requirements.txt`

**Problem**: Training accuracy stuck at low value
**Solution**: Try running step 3 again (random initialization affects learning)

**Problem**: Model file not found in step 4 or 5
**Solution**: Make sure you completed step 3 (training) first

---

## Complete Terminal Walkthrough

Here's what you'll see when running each step:

### Step 1: Understanding the Data
```bash
$ python3 step1_understand_data.py

STEP 1: Understanding the Training Data

What is training data?
----------------------------------------------------------------------
Training data is a collection of examples that we use to teach
the neural network. Each example consists of:
  - Input: Two numbers to add
  - Output: The correct sum

The network will study these examples and learn the pattern
of addition, so it can predict sums for new numbers it hasn't seen.

Generating 10,000 random addition problems...
✓ Generated 10000 training examples
✓ Saved to: data/training_data.csv

Sample Training Data:
Number 1     Number 2     Sum         
----------------------------------------
49           53           102         
79           23           102         
53           5            58          
63           94           157         
...

Dataset Statistics:
Total examples: 10,000
Input features: 2

Input Range:
  Minimum: 0
  Maximum: 100
  Average: 50.13

Output Range (Sums):
  Minimum: 0
  Maximum: 200
  Average: 100.26

What's Next?
----------------------------------------------------------------------
Now that you understand the data, the next step is to build
the neural network architecture that will learn from this data.

Run: python step2_build_network.py
```

### Step 2: Building the Network
```bash
$ python3 step2_build_network.py

STEP 2: Building the Neural Network

What is a neural network?
----------------------------------------------------------------------
A neural network is a computational model inspired by the brain.
It consists of layers of 'neurons' that process information.

Our network will have 4 layers:
  1. Input Layer (2 neurons) - receives the two numbers
  2. Hidden Layer 1 (10 neurons) - learns patterns
  3. Hidden Layer 2 (10 neurons) - deeper understanding
  4. Output Layer (1 neuron) - produces the sum

Creating neural network...
✓ Network created successfully!

Neural Network Architecture:
Input Layer: 2 neurons
  → 20 connections to next layer
Hidden Layer 1: 10 neurons
  → 100 connections to next layer
Hidden Layer 2: 10 neurons
  → 10 connections to next layer
Output Layer: 1 neuron
Total Parameters: 141

Testing Untrained Network:
----------------------------------------------------------------------
Let's see what the network predicts BEFORE training...
(It will be very wrong because it hasn't learned yet!)

Question: What is 5 + 7?
Correct Answer: 12
Untrained Network's Guess: 3.47
Error: 8.53

As you can see, the untrained network makes random guesses!
This is because the weights are initialized randomly.

What's Next?
----------------------------------------------------------------------
Now that we have built the network, we need to train it.
Training means showing it thousands of examples so it can
learn the pattern of addition and make accurate predictions.

Run: python step3_train_model.py
```

### Step 3: Training the Model
```bash
$ python3 step3_train_model.py

STEP 3: Training the Neural Network

What is training?
----------------------------------------------------------------------
Training is the process where the network learns from examples.
Think of it like studying for an exam:
  • Show the network a problem: 5 + 7
  • It guesses: 13.5
  • We tell it the correct answer: 12
  • It adjusts its 'knowledge' (weights) to do better next time

After seeing thousands of examples, it learns the pattern!

Loading training data...
✓ Loaded 10000 examples
Splitting data into training (80%) and validation (20%) sets...
✓ Training set: 8000 examples
✓ Validation set: 2000 examples

Creating neural network...
✓ Network created

Training Configuration:
----------------------------------------------------------------------
Epochs: 100
  (How many times to go through all training data)
Learning Rate: 0.01
  (How big of adjustments to make to weights)
Batch Size: 32
  (How many examples to process before updating weights)

Press Enter to start training...

Starting Training...
Total samples: 8000
Batch size: 32
Batches per epoch: 250
Learning rate: 0.01
Epochs: 100
Epoch 1/100 - Loss: 2847.4321 - Accuracy: 8.23% - Time: 0.45s
Epoch 10/100 - Loss: 234.5678 - Accuracy: 67.45% - Time: 0.38s
Epoch 20/100 - Loss: 45.2345 - Accuracy: 85.12% - Time: 0.36s
Epoch 30/100 - Loss: 18.9876 - Accuracy: 92.34% - Time: 0.37s
Epoch 40/100 - Loss: 9.4567 - Accuracy: 95.67% - Time: 0.36s
Epoch 50/100 - Loss: 5.8901 - Accuracy: 96.89% - Time: 0.37s
Epoch 60/100 - Loss: 3.9876 - Accuracy: 97.45% - Time: 0.36s
Epoch 70/100 - Loss: 2.8765 - Accuracy: 97.89% - Time: 0.37s
Epoch 80/100 - Loss: 2.1234 - Accuracy: 98.12% - Time: 0.36s
Epoch 90/100 - Loss: 1.6789 - Accuracy: 98.34% - Time: 0.37s
Epoch 100/100 - Loss: 1.3456 - Accuracy: 98.56% - Time: 0.36s
Training completed in 37.82 seconds
Final training accuracy: 98.56%
Final validation accuracy: 97.89%

Testing the Trained Network:
----------------------------------------------------------------------
Let's see how well it learned!

5 + 7 = 12
  Network predicts: 12.03
  Error: 0.03

15 + 23 = 38
  Network predicts: 37.98
  Error: 0.02

50 + 50 = 100
  Network predicts: 100.12
  Error: 0.12

Saving trained model...

Model saved successfully to: models/trained_model.pkl
Model size: 4.52 KB

What's Next?
----------------------------------------------------------------------
Now that the model is trained, let's evaluate its performance
on test data it has never seen before.

Run: python step4_test_model.py
```

### Step 4: Testing the Model
```bash
$ python3 step4_test_model.py

STEP 4: Testing the Trained Model

What is testing?
----------------------------------------------------------------------
Testing evaluates how well the model performs on NEW data
it has never seen during training. This tells us:
  • Did the model actually learn the pattern?
  • Or did it just memorize the training examples?

A good model performs well on both training AND test data.

Loading trained model...
Model loaded successfully from: models/trained_model.pkl

Loading test data...
✓ Test set: 2000 examples

Evaluating model performance...

MODEL EVALUATION RESULTS
Test samples: 2000

Error Metrics:
------------------------------------------------------------
Mean Squared Error (MSE):      1.4523
Root Mean Squared Error (RMSE): 1.2051
Mean Absolute Error (MAE):      0.4567
Max Error:                      3.8901
Standard Deviation of Error:    0.8234

Accuracy Metrics (within tolerance):
------------------------------------------------------------
Within 0.5: 97.85%
Within 1.0: 99.12%
Within 2.0: 99.89%
Within 5.0: 100.00%

Press Enter to see sample predictions...

Sample Predictions:
Num1     Num2     True Sum     Predicted    Error     
----------------------------------------------------------------------
23       45       68.0         67.98        0.02      
89       11       100.0        100.13       0.13      
5        95       100.0        99.87        0.13      
...

Interpreting the Results:
🎉 EXCELLENT! Your model performs very well!
   With 97.9% accuracy (within 0.5), the model has
   successfully learned how to add numbers.

Remember: Neural networks are approximate learners!
For exact math, use a calculator. For patterns in messy data
(like images, text, etc.), neural networks excel!

What's Next?
----------------------------------------------------------------------
Now that you've tested the model, you can use it interactively
to make predictions on any numbers you want!

Run: python step5_use_model.py
```

### Step 5: Interactive Usage
```bash
$ python3 step5_use_model.py

STEP 5: Use Your Model Interactively

Congratulations! 🎉
----------------------------------------------------------------------
You've successfully:
  ✓ Generated training data
  ✓ Built a neural network from scratch
  ✓ Trained it to learn addition
  ✓ Tested its performance

Now let's use your AI model to solve addition problems!

Loading your trained model...
Model loaded successfully from: models/trained_model.pkl

INTERACTIVE MODE

Instructions:
  • Type an addition problem (e.g., '5 + 7')
  • The model will predict the answer
  • Type 'quit' or 'exit' to stop
  • Type 'info' to see model information

----------------------------------------------------------------------

Your problem: 25 + 17

Problem:           25 + 17
AI Prediction:     42.01
Actual Answer:     42
Error:             0.01
Accuracy:          ⭐⭐⭐ Excellent!

Your problem: 88 + 12

Problem:           88 + 12
AI Prediction:     99.98
Actual Answer:     100
Error:             0.02
Accuracy:          ⭐⭐⭐ Excellent!

Your problem: quit

Thank you for using the neural network!
You now understand how AI models are built and trained from scratch!

LEARNING JOURNEY COMPLETE!

You've learned:
  • What neural networks are and how they work
  • How to build a network from scratch (no frameworks!)
  • How training works (forward & backward propagation)
  • How to evaluate model performance
  • How to save and load trained models

Next Steps:
  • Read BEGINNER_GUIDE.md for deeper understanding
  • Modify the code to learn other operations (-, ×, ÷)
  • Try different network architectures
  • Experiment with hyperparameters
  • Build more complex AI projects!

Remember: This is a REAL neural network, built from scratch!
The same principles power ChatGPT, image generators, and more.

Happy Learning! 🚀🧠
```

---

## Learning Resources

For deeper understanding, check out `BEGINNER_GUIDE.md` which explains:
- What neural networks are (in simple terms)
- How neurons work
- The mathematics behind learning
- Why we need activation functions
- How backpropagation works

---

## License

This project is for educational purposes. Feel free to modify and experiment!

---

**Happy Learning! 🚀🧠**
# neural-network-from-scratch
