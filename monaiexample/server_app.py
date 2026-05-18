"""monaiexample: A Flower / MONAI app."""

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
import matplotlib.pyplot as plt
from monaiexample.task import load_model

# Create ServerApp
# app = ServerApp()



# @app.main()
# def main(grid: Grid, context: Context) -> None:
#     """Main entry point for the ServerApp."""

#     # Read run config
#     fraction_train: float = context.run_config["fraction-train"]
#     num_rounds: int = context.run_config["num-server-rounds"]
#     num_supernodes = context.run_config.get("num-supernodes", 3)
    
#     print("RUN CONFIG:", context.run_config)
#     # Load global model
#     model = load_model()
#     arrays = ArrayRecord(model.state_dict())

#     # Initialize FedAvg strategy
#     #strategy = FedAvg(fraction_train=fraction_train)
#     strategy = FedAvg(
#     fraction_train=1.0,
#     fraction_evaluate=1.0,
#         )
#     # Start strategy, run FedAvg for `num_rounds`
#     result = strategy.start(
#         grid=grid,
#         initial_arrays=arrays,
#         num_rounds=num_rounds,
#     )

#     # Save final model to disk
#     final_model_name = "final_model.pt"
#     print(f"\nSaving {final_model_name} to disk...")
#     state_dict = result.arrays.to_torch_state_dict()
#     torch.save(state_dict, final_model_name)





app = ServerApp()


def plot_hospitals():
    plt.figure(figsize=(6,4))

    hospitals = ["Hôpital 1", "Hôpital 2", "Hôpital 3"]
    x = [1, 2, 3]

    plt.scatter(x, [1,1,1], s=200)

    for i, h in enumerate(hospitals):
        plt.text(x[i], 1.05, h, ha="center")

    plt.title("Federated Learning - 3 Hospitals (Clients)")
    plt.axis("off")
    plt.savefig("hospitals.png")
    plt.close()


@app.main()
def main(grid: Grid, context: Context) -> None:

    num_rounds = context.run_config["num-server-rounds"]
    fraction_train = context.run_config["fraction-train"]
    num_rounds: int = context.run_config["num-server-rounds"]
    num_supernodes = context.run_config.get("num-supernodes", 3)
    model = load_model()
    arrays = ArrayRecord(model.state_dict())

    strategy = FedAvg(
    fraction_train=1.0,
    fraction_evaluate=1.0,
        )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
    )

    # ------------------------
    # PLOT HOSPITALS (après run)
    # ------------------------
    plot_hospitals()

    # ------------------------
    # METRICS SAFE EXTRACTION
    # ------------------------
    train_metrics = result.train_metrics_clientapp or {}
    eval_metrics = result.evaluate_metrics_clientapp or {}

    rounds = sorted(train_metrics.keys())

    losses = []
    accuracies = []

    for r in rounds:
        if "train_loss" in train_metrics[r]:
            losses.append(float(train_metrics[r]["train_loss"]))
        if "eval_acc" in eval_metrics.get(r, {}):
            accuracies.append(float(eval_metrics[r]["eval_acc"]))

    # ------------------------
    # LOSS GRAPH
    # ------------------------
    if losses:
        plt.figure()
        plt.plot(rounds[:len(losses)], losses, marker="o")
        plt.title("Training Loss")
        plt.xlabel("Round")
        plt.ylabel("Loss")
        plt.grid()
        plt.savefig("loss.png")
        plt.close()

    # ------------------------
    # ACCURACY GRAPH
    # ------------------------
    if accuracies:
        plt.figure()
        plt.plot(rounds[:len(accuracies)], accuracies, marker="o")
        plt.title("Evaluation Accuracy")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.grid()
        plt.savefig("accuracy.png")
        plt.close()

    print("Saved: hospitals.png, loss.png, accuracy.png")

    torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")