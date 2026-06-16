"""
MARFL Training Script.

Demonstrates the MARFL (Multi-Aggregation Robust Federated Learning) algorithm
with the FLEX framework. Trains a federated model on MNIST with 20 nodes and
25 rounds, using the dynamic multi-stage aggregation.

Phase 1 (rounds 1-12): Ag. Rob — Multi-Krum strict
Phase 2 (rounds 13-25): Ag. Combinada — Krum filter + Trimmed Mean + Momentum
"""
from copy import deepcopy
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from networks_execution import ExecutionNetwork
from networks_models import *
from process_data import load_and_preprocess_horizontal, mnist_transform

from flex.pool import (
    init_server_model,
    FlexPool,
    collect_client_diff_weights_pt,
    set_aggregated_diff_weights_pt,
)
from flex.model import FlexModel
from flex.pool.decorators import deploy_server_model

# MARFL imports
from marfl import MARFLConfig, marfl_aggregate, set_marfl_config, set_marfl_round

# ---- Configuration ----
DATASET = "mnist"
N_NODES = 20
N_ROUNDS = 25
CLIENTS_PER_ROUND = 10

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load data
flex_data, server_id = load_and_preprocess_horizontal(
    dataname=DATASET, trasnform=False, nodes=N_NODES
)

# Configure MARFL
marfl_config = MARFLConfig(n_rounds=N_ROUNDS, n_nodes=N_NODES)
set_marfl_config(marfl_config)

# Network setup
net_config = ExecutionNetwork()


@init_server_model
def build_server_model():
    server_flex_model = FlexModel()
    criterion, model, optimizer = net_config.for_fd_server_model_config()
    server_flex_model["model"] = model.to(device)
    server_flex_model["criterion"] = criterion
    server_flex_model["optimizer_func"] = optimizer
    server_flex_model["optimizer_kwargs"] = {}
    return server_flex_model


def train(client_flex_model: FlexModel, client_data):
    train_dataset = client_data.to_torchvision_dataset(transform=mnist_transform())
    client_dataloader = DataLoader(train_dataset, batch_size=256)
    model = client_flex_model["model"]

    state_dict_v = deepcopy(model.state_dict())
    gradients = {
        name: param.grad.clone() if param.grad is not None else torch.zeros_like(param)
        for name, param in model.named_parameters()
    }

    model = model.to(device)
    client_flex_model["previous_model"] = deepcopy(model)
    client_flex_model["previous_model"].load_state_dict(state_dict_v)
    for name, param in client_flex_model["previous_model"].named_parameters():
        if name in gradients:
            param.grad = gradients[name]

    optimizer = client_flex_model["optimizer_func"]
    criterion = client_flex_model["criterion"]
    net_config.trainNetwork(
        local_epochs=1,
        criterion=criterion,
        optimizer=optimizer,
        momentum=0.9,
        lr=0.005,
        trainloader=client_dataloader,
        testloader=None,
        model=model,
    )
    return client_flex_model


def evaluate_global_model(server_flex_model: FlexModel, test_data):
    model = server_flex_model["model"]
    model.eval()
    test_loss = 0
    test_acc = 0
    total_count = 0
    model = model.to(device)
    criterion = server_flex_model["criterion"]
    test_dataset = test_data.to_torchvision_dataset(transform=mnist_transform())
    test_dataloader = DataLoader(
        test_dataset, batch_size=256, shuffle=True, pin_memory=False
    )
    losses = []
    with torch.no_grad():
        for data, target in test_dataloader:
            total_count += target.size(0)
            data, target = data.to(device), target.to(device)
            output = model(data)
            losses.append(criterion(output, target).item())
            pred = output.data.max(1, keepdim=True)[1]
            test_acc += pred.eq(target.data.view_as(pred)).long().cpu().sum().item()

    test_loss = sum(losses) / len(losses)
    test_acc /= total_count
    return test_loss, test_acc


@deploy_server_model
def deploy_serv(server_flex_model: FlexModel):
    state_dict_save = deepcopy(server_flex_model["model"].state_dict())
    grad_save = {
        name: param.grad.clone()
        if param.grad is not None
        else torch.zeros_like(param)
        for name, param in server_flex_model["model"].named_parameters()
    }
    new_model = deepcopy(server_flex_model)
    new_model["model"].load_state_dict(state_dict_save)
    for name, param in new_model["model"].named_parameters():
        if name in grad_save:
            param.grad = grad_save[name]
    return new_model


def clean_up_models(client_model: FlexModel, _):
    import gc

    client_model.clear()
    gc.collect()


def train_n_rounds():
    pool = FlexPool.client_server_pool(
        fed_dataset=flex_data, server_id=server_id, init_func=build_server_model
    )

    results = []

    for i in tqdm(range(N_ROUNDS), desc="Training Rounds"):
        # Update MARFL round state BEFORE aggregation
        set_marfl_round(i)

        print(f"\n{'='*60}")
        print(f"Round {i + 1}/{N_ROUNDS}")

        selected_clients_pool = pool.clients.select(CLIENTS_PER_ROUND)
        selected_clients = selected_clients_pool.clients

        # Deploy server model to selected clients
        pool.servers.map(deploy_serv, selected_clients)

        # Local training on each selected client
        selected_clients.map(train)

        # Collect weight diffs from clients
        pool.aggregators.map(collect_client_diff_weights_pt, selected_clients)

        # MARFL aggregation (replaces fed_avg)
        pool.aggregators.map(marfl_aggregate)

        # Send aggregated weights to server
        pool.aggregators.map(set_aggregated_diff_weights_pt, pool.servers)

        # Evaluate global model
        metrics = pool.servers.map(evaluate_global_model)

        # Clean up client models
        selected_clients.map(clean_up_models)

        loss, acc = metrics[0]
        results.append({"round": i + 1, "loss": loss, "accuracy": acc})
        print(f"Test acc: {acc:.4f}, test loss: {loss:.4f}")

    # Print final summary
    print(f"\n{'='*60}")
    print("MARFL Training Complete")
    print(f"{'='*60}")
    print(f"Final accuracy: {results[-1]['accuracy']:.4f}")
    print(f"Best accuracy: {max(r['accuracy'] for r in results):.4f}")
    print(
        f"Phase transition at round {marfl_config.transition_round} "
        f"({marfl_config.transition_fraction * 100:.0f}%)"
    )

    return results


if __name__ == "__main__":
    results = train_n_rounds()
