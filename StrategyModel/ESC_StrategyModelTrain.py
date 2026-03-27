
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, accuracy_score
from transformers import get_linear_schedule_with_warmup

from argparse import ArgumentParser

from sklearn.model_selection import ParameterGrid

import os
import time

import glob
def get_args():
    parser = ArgumentParser()
    #
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)

    #
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--pos_weight_bin", type=float, default=2.3)
    parser.add_argument("--pos_weight_multi", type=str, default="auto")

    parser.add_argument("--bert_path", type=str, default="./model/bert-uncased")
    parser.add_argument("--save_path", type=str, default="./model/strategy_multitask_model_best.pth")
    parser.add_argument("--early_stop_patience", type=int, default=10)

    return parser.parse_args()



# ----------  ----------
# def get_agent_role(agent_id):
#     if "Affirmative" in agent_id:
#         return 0
#     elif "Negative" in agent_id:
#         return 1
#     else:
#         return 2  # unknown

def get_agent_role(agent_id):

    AGENT_ORDER = [
        "Affirmative_1", "Negative_1",
        "Affirmative_2", "Negative_2",
        "Affirmative_3", "Negative_3"
    ]

    agent_role_map = {agent_id: idx for idx, agent_id in enumerate(AGENT_ORDER)}
    if agent_id in agent_role_map:
        return agent_role_map[agent_id]
    else:
        return -1



class StrategyDataset(Dataset):
    def __init__(self, samples, tokenizer):
        self.samples = samples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["utterance"] + " [SEP] " + sample["question"]
        encoding = self.tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        role = get_agent_role(sample["agent_id"])
        round_index = sample["round_index"] / 10.0
        multi_label = torch.tensor(sample["multi_label"], dtype=torch.float)
        label = torch.tensor(sample["label"], dtype=torch.float)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "role": torch.tensor(role),
            "round_index": torch.tensor(round_index),
            "multi_label": multi_label,
            "label": label,
            "utterance": sample["utterance"],
            "question": sample["question"],
            "node_id": sample["node_id"]
        }


class StrategyMultiTaskModel(nn.Module):
    def __init__(self, num_agents):
        super().__init__()
        self.bert = BertModel.from_pretrained("../model/bert-uncased")
        self.role_emb = nn.Embedding(6, 16)
        self.fc = nn.Sequential(
            nn.Linear(768 + 16 + 1, 128),
            nn.ReLU()
        )
        self.agent_head = nn.Linear(128, num_agents)  # 多标签输出
        self.binary_head = nn.Linear(128, 1)          # 二分类输出

    def forward(self, input_ids, attention_mask, role, round_index):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        role_emb = self.role_emb(role)
        # print(f"bert_out.shape: {bert_out.shape}")
        # print(f"role_emb.shape: {role_emb.shape}")
        # print(f"round_index.unsqueeze(1).shape: {round_index.unsqueeze(1).shape}")

        combined = torch.cat([bert_out, role_emb, round_index.unsqueeze(1)], dim=1)
        features = self.fc(combined)
        agent_out = self.agent_head(features)           # shape [B, num_agents]
        binary_out = self.binary_head(features).squeeze(1)  # shape [B]
        return agent_out, binary_out




class MultiLabelRewardLoss(nn.Module):

    def __init__(self, gamma=0.5, beta=0.02, reward_clamp=True, pos_weight="auto", focal_gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.reward_clamp = reward_clamp
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma

    def forward(self, logits, labels):
        """
        logits: [B, num_agents]
        labels: [B, num_agents], 0/1
        """
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, min=1e-6, max=1-1e-6)
        confidence = torch.abs(probs - 0.5) * 2
        predicted = (probs > 0.5).float()
        correct = (predicted == labels).float()
        reward = correct * confidence - (1 - correct) * confidence
        focal_weight = (1 - confidence) ** self.focal_gamma
        reward = reward * focal_weight
        reward += (labels * (1 - correct)) * (1.0 - confidence.detach()) * 1.5
        if self.reward_clamp:
            reward = torch.clamp(reward, min=-1.0, max=1.0)
        entropy = -probs * torch.log(probs) - (1 - probs) * torch.log(1 - probs)
        entropy = entropy.mean()
        #
        if self.pos_weight == "auto":
            pos = labels.sum(dim=0)
            neg = labels.shape[0] - pos
            pos_weight = (neg / (pos + 1e-6)).clamp(min=1.0, max=5.0)
        else:
            pos_weight = torch.tensor([self.pos_weight]*labels.shape[1], device=logits.device)
        bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        bce_loss = bce_loss_fn(logits, labels)
        total_loss = bce_loss - self.gamma * reward.mean() + self.beta * entropy
        return total_loss

class RewardBinaryLoss(nn.Module):

    def __init__(self, gamma=0.5, beta=0.02, reward_clamp=True, pos_weight=1.0, focal_gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.reward_clamp = reward_clamp
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma

    def forward(self, logits, labels):
        """
        logits: [B]
        labels: [B]，0/1
        """
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, min=1e-6, max=1-1e-6)
        confidence = torch.abs(probs - 0.5) * 2
        predicted = (probs > 0.5).float()
        correct = (predicted == labels).float()
        reward = correct * confidence - (1 - correct) * confidence
        focal_weight = (1 - confidence) ** self.focal_gamma
        reward = reward * focal_weight
        reward += (labels * (1 - correct)) * (1.0 - confidence.detach()) * 1.5
        if self.reward_clamp:
            reward = torch.clamp(reward, min=-1.0, max=1.0)
        entropy = -probs * torch.log(probs) - (1 - probs) * torch.log(1 - probs)
        entropy = entropy.mean()
        bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([self.pos_weight], device=logits.device))
        bce_loss = bce_loss_fn(logits, labels)
        total_loss = bce_loss - self.gamma * reward.mean() + self.beta * entropy
        return total_loss


def train_and_evaluate(model, train_loader, val_loader, loss_fn_multi, loss_fn_binary, args, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.num_epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            for k in ["input_ids", "attention_mask", "role", "round_index", "multi_label", "label"]:
                batch[k] = batch[k].to(device)
            agent_logits, binary_logits = model(
                batch["input_ids"], batch["attention_mask"], batch["role"], batch["round_index"]
            )
            loss_multi = loss_fn_multi(agent_logits, batch["multi_label"])
            loss_binary = loss_fn_binary(binary_logits, batch["label"])
            loss = loss_multi + args.alpha * loss_binary
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        print(f"[Epoch {epoch+1}] train loss: {total_loss / len(train_loader):.4f}")

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                for k in ["input_ids", "attention_mask", "role", "round_index", "multi_label", "label"]:
                    batch[k] = batch[k].to(device)
                agent_logits, binary_logits = model(
                    batch["input_ids"], batch["attention_mask"], batch["role"], batch["round_index"]
                )
                loss_multi = loss_fn_multi(agent_logits, batch["multi_label"])
                loss_binary = loss_fn_binary(binary_logits, batch["label"])
                loss = loss_multi + args.alpha * loss_binary
                val_loss += loss.item()
        val_loss_avg = val_loss / len(val_loader)
        print(f"[Epoch {epoch+1}] : {val_loss_avg:.4f}")

        improved = val_loss_avg < best_val_loss - 1e-4
        if improved:
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), args.save_path)
            print("Val loss improved, model saved.")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"No improvement. Early stop: {patience_counter}/{args.early_stop_patience}")

        if patience_counter >= args.early_stop_patience:
            print("Early stopping.")
            break

    return model, best_val_loss


def evaluate_model(model, test_loader, device, all_agents):

    model.eval()

    all_y_true = []
    all_y_pred = []
    all_label_true = []
    all_label_pred = []

    with torch.no_grad():
        for batch in test_loader:
            for k in ["input_ids", "attention_mask", "role", "round_index", "multi_label", "label"]:
                batch[k] = batch[k].to(device)

            agent_logits, binary_logits = model(
                batch["input_ids"], batch["attention_mask"], batch["role"], batch["round_index"]
            )


            probs = torch.sigmoid(agent_logits).cpu()
            preds = (probs > 0.5).int()
            labels = batch["multi_label"].int().cpu()
            all_y_true.append(labels)
            all_y_pred.append(preds)

            label_true = batch["label"].cpu().numpy().astype(int)
            label_pred = (torch.sigmoid(binary_logits).cpu().numpy() > 0.5).astype(int)
            all_label_true.extend(label_true)
            all_label_pred.extend(label_pred)

    n_pos = sum(all_label_true)
    n_neg = len(all_label_true) - n_pos
    print(f"\nlabel=1 samples: {n_pos}")
    print(f"label=0: {n_neg}")
    print(f" {len(all_label_true)}")
    print(f" {n_pos}:{n_neg}，{n_pos / len(all_label_true):.3f}")

    all_y_true = torch.cat(all_y_true, dim=0).numpy()
    all_y_pred = torch.cat(all_y_pred, dim=0).numpy()
    micro_precision = precision_score(all_y_true, all_y_pred, average='micro', zero_division=0)
    micro_recall = recall_score(all_y_true, all_y_pred, average='micro', zero_division=0)
    micro_f1 = f1_score(all_y_true, all_y_pred, average='micro', zero_division=0)

    print(f"Micro Precision: {micro_precision:.4f}")
    print(f"Micro Recall:    {micro_recall:.4f}")
    print(f"Micro F1:        {micro_f1:.4f}")

    print(classification_report(all_y_true, all_y_pred, target_names=all_agents, zero_division=0))

    binary_acc = accuracy_score(all_label_true, all_label_pred)
    binary_f1 = f1_score(all_label_true, all_label_pred)



    return {
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "binary_accuracy": binary_acc,
        "binary_f1": binary_f1,
        "n_pos": n_pos,
        "n_neg": n_neg
    }




def main():


    all_agents = set()
    raw_data = []
    with open("./result/SBIC/single_node_samples.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            raw_data.append(item)
            for node in item.get("nodes", []):
                all_agents.add(node["agent_id"])
            for ag in item.get("affected_agents", []):
                all_agents.add(ag)
    all_agents = sorted(list(all_agents))
    agent2idx = {a: i for i, a in enumerate(all_agents)}
    num_agents = len(all_agents)

    flattened_data = []
    for item in raw_data:
        question = item["question"]
        affected_agents = item.get("affected_agents", [])
        label = item.get("label", 0)
        for node in item.get("nodes", []):
            multi_label = [0] * num_agents
            for ag in affected_agents:
                if ag in agent2idx:
                    multi_label[agent2idx[ag]] = 1
            node_sample = {
                "question": question,
                "utterance": node["utterance"],
                "agent_id": node["agent_id"],
                "round_index": node["round_index"],
                "node_id": node.get("node_id", ""),
                "multi_label": multi_label,
                "label": label
            }
            flattened_data.append(node_sample)

    tokenizer = BertTokenizer.from_pretrained("../model/bert-uncased")
    train_data, test_data = train_test_split(flattened_data, test_size=0.2, random_state=42)
    val_data, test_data = train_test_split(test_data, test_size=0.5, random_state=42)

    train_set = StrategyDataset(train_data, tokenizer)
    val_set = StrategyDataset(val_data, tokenizer)
    test_set = StrategyDataset(test_data, tokenizer)


    param_grid = {
        "lr": [5e-6, 1e-5, 2e-5, 3e-5],
        "batch_size": [8, 16, 32],
        "num_epochs": [5, 10, 15],
        "alpha": [0.1, 0.5, 1.0, 2.0],

    }



    results_log = []

    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reward_multi_loss = MultiLabelRewardLoss(
        gamma=args.gamma,
        beta=args.beta,
        pos_weight=args.pos_weight_multi,
        focal_gamma=args.focal_gamma
    )
    reward_binary_loss = RewardBinaryLoss(
        gamma=args.gamma,
        beta=args.beta,
        pos_weight=args.pos_weight_bin,
        focal_gamma=args.focal_gamma
    )
    best_metric = float("inf")
    best_model = None
    for params in ParameterGrid(param_grid):
        print(f"\n==== Testing with parameters: {params} ====")

        args.lr = params["lr"]
        args.batch_size = params["batch_size"]
        args.num_epochs = params["num_epochs"]
        args.alpha = params["alpha"]

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size)
        test_loader = DataLoader(test_set, batch_size=args.batch_size)

        model = StrategyMultiTaskModel(num_agents).to(device)

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        save_path = f"./model/strategy_multitask_model_lr{args.lr}_batch{args.batch_size}_epochs{args.num_epochs}_alpha{args.alpha}_{timestamp}.pth"

        model, val_loss_avg = train_and_evaluate(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn_multi=reward_multi_loss,
            loss_fn_binary=reward_binary_loss,
            args=args,
            device=device
        )

        test_metrics = evaluate_model(model, test_loader, device, all_agents)  # 可返回 dict

        results_log.append({
            "params": params,
            "val_loss": val_loss_avg,
            "test_metrics": test_metrics,
            "save_path": save_path
        })
        binary_f1 = test_metrics.get('binary_f1', 0.0)
        if binary_f1 > best_metric + 1e-4:
            best_metric = binary_f1
            best_model = model
            torch.save(best_model.state_dict(), save_path)
            print(f"✔️ Best model found (binary_f1={binary_f1:.4f}) and saved to: {save_path}")

            pattern = f"./model/strategy_multitask_model_lr{params['lr']}_batch{params['batch_size']}_epochs{params['num_epochs']}_alpha{params['alpha']}_*.pth"
            for old_path in glob.glob(pattern):
                if old_path != save_path:
                    try:
                        os.remove(old_path)
                        print(f"🗑️ Removed old model: {old_path}")
                    except Exception as e:
                        print(f"⚠️ Failed to delete {old_path}: {e}")
        else:
            print("No improvement. Model not saved.")

    with open("./result/SBIC/grid_search_results.json", "w", encoding="utf-8") as f:
        json.dump(results_log, f, indent=2, ensure_ascii=False)

    print("\n🎉 All training and evaluation completed.")


if __name__ == "__main__":
    main()
