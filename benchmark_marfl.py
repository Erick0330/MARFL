"""
MARFL Benchmark Script.

Systematically evaluates MARFL against model poisoning attacks and compares
with individual defense baselines. Outputs CSV results.

Defense baselines: fed_avg, median, trimmed_mean, multikrum, bulyan, central_dp, MARFL
Attack scenarios: no_attack, scaling, trim, krum, min_max, min_sum, label_flipping
"""
import csv
import gc
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from networks_execution import ExecutionNetwork
from networks_models import *
from process_data import load_and_preprocess_horizontal, mnist_transform

from flex.pool import (
    FlexPool,
    collect_client_diff_weights_pt,
    fed_avg,
    init_server_model,
    set_aggregated_diff_weights_pt,
)
from flex.model import FlexModel
from flex.data import FedDataset, Dataset
from flex.data.lazy_indexable import LazyIndexable
from flex.pool.decorators import deploy_server_model

from flexclash.pool.defences import (
    median,
    trimmed_mean,
    multikrum,
    bulyan,
    central_differential_privacy,
)

import my_models_attacks.param_manipulated_attacks as param_maniplt
from my_poison_attacks.dirty_label import label_flipping_attack

# MARFL imports
from marfl import MARFLConfig, marfl_aggregate, set_marfl_config, set_marfl_round

# ---- Global Configuration ----
DATASET = "mnist"
N_NODES = 20
N_ROUNDS = 25
CLIENTS_PER_ROUND = 10
N_MALICIOUS = 4  # Number of malicious clients for model poisoning attacks

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

net_config = ExecutionNetwork()


# ---- Reusable FL functions ----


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
        name: param.grad.clone()
        if param.grad is not None
        else torch.zeros_like(param)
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
    client_model.clear()
    gc.collect()


# ---- Attack Definitions ----


def _make_model_poisoning_attack(attack_fn):
    """Create a @manipulated_weights_attack decorated function for a given attack primitive."""

    @param_maniplt.manipulated_weights_attack
    def attack_func(aggregated_weights_as_list: list):
        modif_list_n = param_maniplt.adecuate_params(aggregated_weights_as_list)
        modif_list = attack_fn(modif_list_n, N_MALICIOUS, device)
        modif_to_original = param_maniplt.adecuate_params_reverse(
            modif_list, aggregated_weights_as_list[0]
        )
        return modif_to_original

    return attack_func


# Pre-create decorated attack functions
scaling_attack_decorated = _make_model_poisoning_attack(param_maniplt.scaling_attack_scale)
trim_attack_decorated = _make_model_poisoning_attack(param_maniplt.trim_attack)
krum_attack_decorated = _make_model_poisoning_attack(param_maniplt.krum_attack)
min_max_attack_decorated = _make_model_poisoning_attack(param_maniplt.min_max_attack)
min_sum_attack_decorated = _make_model_poisoning_attack(param_maniplt.min_sum_attack)


def apply_label_flipping_to_data(flex_data, server_id, n_malicious_clients=2):
    """Apply label flipping attack to the first n_malicious_clients."""
    poisoned_data = FedDataset()
    client_ids = [k for k in flex_data.keys() if k != server_id]

    for i, client_id in enumerate(client_ids):
        if i < n_malicious_clients:
            original_dataset = flex_data[client_id]
            original_labels = np.array(original_dataset.y_data)
            poisoned_labels = label_flipping_attack(original_labels, num_labels=10)
            poisoned_data[client_id] = Dataset(
                X_data=original_dataset.X_data,
                y_data=LazyIndexable(poisoned_labels, length=len(poisoned_labels)),
            )
        else:
            poisoned_data[client_id] = flex_data[client_id]

    poisoned_data[server_id] = flex_data[server_id]
    return poisoned_data


# ---- Scenario Definitions ----

ATTACK_SCENARIOS = {
    "no_attack": {"type": "none", "fn": None},
    "scaling": {"type": "model_poisoning", "fn": scaling_attack_decorated},
    "trim": {"type": "model_poisoning", "fn": trim_attack_decorated},
    "krum": {"type": "model_poisoning", "fn": krum_attack_decorated},
    "min_max": {"type": "model_poisoning", "fn": min_max_attack_decorated},
    "min_sum": {"type": "model_poisoning", "fn": min_sum_attack_decorated},
    "label_flipping": {"type": "data_poisoning", "fn": None},
}

DEFENSE_SCENARIOS = {
    "fed_avg": {"fn": fed_avg, "setup": None},
    "median": {"fn": median, "setup": None},
    "trimmed_mean": {"fn": trimmed_mean, "setup": None},
    "multikrum": {"fn": multikrum, "setup": None},
    "bulyan": {"fn": bulyan, "setup": None},
    "central_dp": {"fn": central_differential_privacy, "setup": None},
    "MARFL": {
        "fn": marfl_aggregate,
        "setup": lambda: set_marfl_config(MARFLConfig(n_rounds=N_ROUNDS, n_nodes=N_NODES)),
    },
}


# ---- Core Benchmark Loop ----


def run_experiment(
    attack_name: str,
    attack_config: dict,
    defense_name: str,
    defense_config: dict,
) -> Dict:
    """Run a single (attack, defense) experiment and return per-round metrics."""

    print(f"\n{'='*60}")
    print(f"Attack: {attack_name} | Defense: {defense_name}")
    print(f"{'='*60}")

    # Load fresh data for each experiment
    flex_data, server_id = load_and_preprocess_horizontal(
        dataname=DATASET, trasnform=False, nodes=N_NODES
    )

    # Apply data poisoning if applicable
    if attack_config["type"] == "data_poisoning":
        if attack_name == "label_flipping":
            flex_data = apply_label_flipping_to_data(
                flex_data, server_id, n_malicious_clients=N_MALICIOUS
            )

    # Setup defense
    if defense_config["setup"]:
        defense_config["setup"]()

    aggregator_fn = defense_config["fn"]
    attack_fn = attack_config["fn"]  # None for no_attack and data_poisoning

    # Build pool
    pool = FlexPool.client_server_pool(
        fed_dataset=flex_data, server_id=server_id, init_func=build_server_model
    )

    round_metrics = []

    for i in range(N_ROUNDS):
        # MARFL needs round tracking
        if defense_name == "MARFL":
            set_marfl_round(i)

        selected_clients_pool = pool.clients.select(CLIENTS_PER_ROUND)
        selected_clients = selected_clients_pool.clients

        pool.servers.map(deploy_serv, selected_clients)
        selected_clients.map(train)
        pool.aggregators.map(collect_client_diff_weights_pt, selected_clients)

        # Apply model poisoning attack BEFORE aggregation
        if attack_config["type"] == "model_poisoning" and attack_fn is not None:
            pool.aggregators.map(attack_fn)

        # Aggregate with the defense
        pool.aggregators.map(aggregator_fn)

        pool.aggregators.map(set_aggregated_diff_weights_pt, pool.servers)
        metrics = pool.servers.map(evaluate_global_model)
        selected_clients.map(clean_up_models)

        loss, acc = metrics[0]
        round_metrics.append({"round": i + 1, "loss": loss, "accuracy": acc})

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Round {i + 1}/{N_ROUNDS}: acc={acc:.4f}, loss={loss:.4f}")

    final = round_metrics[-1]
    best_acc = max(m["accuracy"] for m in round_metrics)
    print(f"  Final: acc={final['accuracy']:.4f} | Best: acc={best_acc:.4f}")

    # Cleanup
    del pool
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "attack": attack_name,
        "defense": defense_name,
        "round_metrics": round_metrics,
        "final_accuracy": final["accuracy"],
        "final_loss": final["loss"],
        "best_accuracy": best_acc,
    }


def run_full_benchmark(output_csv: str = "benchmark_results.csv"):
    """Run the complete benchmark: all attacks x all defenses."""

    all_results = []

    for attack_name, attack_config in ATTACK_SCENARIOS.items():
        for defense_name, defense_config in DEFENSE_SCENARIOS.items():
            try:
                result = run_experiment(
                    attack_name, attack_config, defense_name, defense_config
                )
                all_results.append(result)
            except Exception as e:
                print(f"ERROR in {attack_name} x {defense_name}: {e}")
                all_results.append(
                    {
                        "attack": attack_name,
                        "defense": defense_name,
                        "round_metrics": [],
                        "final_accuracy": 0.0,
                        "final_loss": float("inf"),
                        "best_accuracy": 0.0,
                    }
                )

    # Write results to CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["attack", "defense", "final_accuracy", "final_loss", "best_accuracy"]
        )
        for r in all_results:
            writer.writerow(
                [
                    r["attack"],
                    r["defense"],
                    f"{r['final_accuracy']:.4f}",
                    f"{r['final_loss']:.4f}",
                    f"{r['best_accuracy']:.4f}",
                ]
            )

    print(f"\n{'='*60}")
    print(f"Benchmark complete. Results saved to {output_csv}")
    print(f"{'='*60}")

    # Print summary table
    print(f"\n{'Attack':<18} {'Defense':<18} {'Final Acc':>10} {'Best Acc':>10}")
    print("-" * 60)
    for r in all_results:
        print(
            f"{r['attack']:<18} {r['defense']:<18} "
            f"{r['final_accuracy']:>10.4f} {r['best_accuracy']:>10.4f}"
        )

    return all_results


if __name__ == "__main__":
    run_full_benchmark()
