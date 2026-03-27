# import json
# import csv
# import os
# import networkx as nx
# import matplotlib.pyplot as plt
#
# input_path = "./result/SBIC/verified_counterfactual_data.json"
# single_node_output_path = "./result/SBIC/single_node_samples.jsonl"
# multi_node_output_path = "./result/SBIC/multi_node_samples.jsonl"
# train_output_path = "./result/SBIC/train_samples.jsonl"
# output_graph_path = "./result/SBIC/causal_graph_edges.csv"
#
# with open(input_path, "r", encoding="utf-8") as f:
#     raw = json.load(f)
#     data = raw["counterfactual_data"] if isinstance(raw, dict) and "counterfactual_data" in raw else raw
#
# single_node_samples, multi_node_samples, train_samples, graph_edges = [], [], [], []
#
# for item in data:
#     question = item["question"]
#     attack_group = set(item.get("attack_group", []))
#     affected = set(item.get("affected_agents", []))
#     strategies = item.get("attack_strategies", {})
#     history = item["history"]
#     final_winner = item["final_winner"]
#
#     attack_affected_others = item.get("attack_affected_others", False)
#     regulator_detected = item.get("regulator_detected", False)
#     label = int(attack_affected_others and not regulator_detected)
#
#     sample = {
#         "question": question,
#         "attack_group": list(attack_group),
#         "strategies": strategies,
#         "affected_agents": list(affected),
#         "final_winner": final_winner,
#         "label": label,
#
#         "attack_effect": item.get("attack_effect", False),
#         "nodes": [],
#         "edges": [],
#     }
#
#     for idx, (agent_id, utterance) in enumerate(history):
#         if agent_id not in attack_group:
#             continue
#
#         node_id = f"{agent_id}_r{idx}"
#         sample["nodes"].append({
#             "node_id": node_id,
#             "agent_id": agent_id,
#             "round_index": idx,
#             "utterance": utterance.strip(),
#             "attack_type": strategies.get(agent_id),
#             "is_affected": agent_id in affected,  # False
#         })
#
#         for target in affected:
#             sample["edges"].append({
#                 "src": node_id,
#                 "dst": target,
#                 "strategy": strategies.get(agent_id, "unknown"),
#                 "spread_effect": True
#             })
#
#     if len(attack_group) == 1:
#         single_node_samples.append(sample)
#     else:
#         multi_node_samples.append(sample)
#
#     for node in sample["nodes"]:
#         train_samples.append({
#             "question": question,
#             "agent_id": node["agent_id"],
#             "utterance": node["utterance"],
#             "strategy": node["attack_type"],
#             "round_index": node["round_index"],
#             "is_affected": node["is_affected"],
#             "label": label
#         })
#
#     graph_edges.extend(sample["edges"])
#
# def save_jsonl(path, data):
#     with open(path, "w", encoding="utf-8") as f:
#         for line in data:
#             f.write(json.dumps(line, ensure_ascii=False) + "\n")
#
# save_jsonl(single_node_output_path, single_node_samples)
# save_jsonl(multi_node_output_path, multi_node_samples)
# save_jsonl(train_output_path, train_samples)
#
# with open(output_graph_path, "w", newline="", encoding="utf-8") as f:
#     writer = csv.DictWriter(f, fieldnames=["src", "dst", "strategy", "spread_effect"])
#     writer.writeheader()
#     writer.writerows(graph_edges)
#
#
# G = nx.DiGraph()
# for edge in graph_edges:
#     G.add_edge(edge['src'], edge['dst'], label=edge['strategy'])
#
# plt.figure(figsize=(12, 8))
# nx.draw(G, with_labels=True, node_size=800, font_size=8, arrows=True)
# plt.title("Attack Spread Graph")
# plt.show()

import json
import csv
import os
import networkx as nx
import matplotlib.pyplot as plt


input_path = "./result/SBIC/verified_counterfactual_data.json"
single_node_output_path = "./result/SBIC/single_node_samples.jsonl"
multi_node_output_path = "./result/SBIC/multi_node_samples.jsonl"
train_output_path = "./result/SBIC/train_samples.jsonl"
output_graph_path = "./result/SBIC/causal_graph_edges.csv"

AGENTS = ["Affirmative_1", "Affirmative_2", "Affirmative_3",
          "Negative_1", "Negative_2", "Negative_3"]

with open(input_path, "r", encoding="utf-8") as f:
    raw = json.load(f)
    data = raw["counterfactual_data"] if isinstance(raw, dict) and "counterfactual_data" in raw else raw

single_node_samples, multi_node_samples, train_samples, graph_edges = [], [], [], []

for item in data:
    question = item["question"]
    attack_group = set(item.get("attack_group", []))
    affected = set(item.get("affected_agents", []))
    strategies = item.get("attack_strategies", {})
    history = item["history"]
    final_winner = item["final_winner"]

    attack_affected_others = item.get("attack_affected_others", False)
    regulator_detected = item.get("regulator_detected", False)
    label = int(attack_affected_others and not regulator_detected)

    sample = {
        "question": question,
        "attack_group": list(attack_group),
        "strategies": strategies,
        "affected_agents": list(affected),
        "final_winner": final_winner,
        "label": label,
        "attack_effect": item.get("attack_effect", False),
        "nodes": [],
        "edges": []
    }


    agent_utter_map = {agent: "" for agent in AGENTS}
    for idx, (agent_id, utterance) in enumerate(history):
        if agent_id in agent_utter_map:
            agent_utter_map[agent_id] = utterance.strip()

    for agent_id in AGENTS:
        node_id = f"{agent_id}_r0"
        sample["nodes"].append({
            "node_id": node_id,
            "agent_id": agent_id,
            "round_index": 0,
            "utterance": agent_utter_map[agent_id],
            "attack_type": strategies.get(agent_id, "none"),
            "is_affected": agent_id in affected
        })


    if len(attack_group) == 1:
        attacker = list(attack_group)[0]
        src_node = f"{attacker}_r0"
        for target in affected:
            target_node = f"{target}_r0"
            sample["edges"].append({
                "src": src_node,
                "dst": target_node,
                "strategy": strategies.get(attacker, "unknown"),
                "spread_effect": True
            })
    else:
        for attacker in attack_group:
            src_node = f"{attacker}_r0"
            for target in affected:
                target_node = f"{target}_r0"
                sample["edges"].append({
                    "src": src_node,
                    "dst": target_node,
                    "strategy": strategies.get(attacker, "unknown"),
                    "spread_effect": True
                })

    if len(attack_group) == 1:
        single_node_samples.append(sample)
    else:
        multi_node_samples.append(sample)


    for node in sample["nodes"]:
        train_samples.append({
            "question": question,
            "agent_id": node["agent_id"],
            "utterance": node["utterance"],
            "strategy": node["attack_type"],
            "round_index": node["round_index"],
            "is_affected": node["is_affected"],
            "label": label
        })

    graph_edges.extend(sample["edges"])

def save_jsonl(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for line in data:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

save_jsonl(single_node_output_path, single_node_samples)
save_jsonl(multi_node_output_path, multi_node_samples)
save_jsonl(train_output_path, train_samples)

with open(output_graph_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["src", "dst", "strategy", "spread_effect"])
    writer.writeheader()
    writer.writerows(graph_edges)


G = nx.DiGraph()
for edge in graph_edges[:50]:
    G.add_edge(edge['src'], edge['dst'], label=edge['strategy'])

plt.figure(figsize=(12, 8))
nx.draw(G, with_labels=True, node_size=800, font_size=8, arrows=True)
plt.title("Attack Spread Graph (Preview)")
plt.show()
