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
