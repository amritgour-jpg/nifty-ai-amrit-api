
from ml_model import train_nifty_model

result = train_nifty_model()

print("\n===== NIFTY MACHINE LEARNING RESULT =====")
print("AI Signal:", result["signal"])
print("Probability of upward movement:",
      round(result["up_probability"], 2), "%")
print("Test accuracy:",
      round(result["test_accuracy"], 2), "%")
print("Training rows:", result["training_rows"])
print("Testing rows:", result["testing_rows"])
