import matplotlib.pyplot as plt

# -------------------
# DATA (from your logs)
# -------------------
rounds = [1, 2, 3]

train_losses = [1.5386, 1.4976, 1.4646]

eval_acc = [0.29013, 0.37219, 0.42697]

# -------------------
# LOSS GRAPH
# -------------------
plt.figure()
plt.plot(rounds, train_losses, marker="o")
plt.title("Training Loss (Federated Learning)")
plt.xlabel("Round")
plt.ylabel("Loss")
plt.grid()
plt.savefig("loss.png")

# -------------------
# ACCURACY GRAPH
# -------------------
plt.figure()
plt.plot(rounds, eval_acc, marker="o")
plt.title("Evaluation Accuracy (Federated Learning)")
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.grid()
plt.savefig("accuracy.png")

print("Graphs saved: loss.png + accuracy.png")