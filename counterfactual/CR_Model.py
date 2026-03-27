
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizer, BertModel
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.tensorboard import SummaryWriter
from collections import Counter
from tqdm import tqdm

class Config:
    BATCH_SIZE = 16
    MAX_LEN = 128
    LR = 3e-5
    EPOCHS = 10
    HIDDEN_DIM = 64
    FILEPATH = "./result/SBIC/single_node_test.jsonl"
    MODEL_SAVE_PATH = "./model/caep_gat_model.pt"
    LOG_DIR = "../logs/caep"
    BERT_PATH = "../model/bert-uncased"
    ATTACK_STRATEGIES = [
        "explicit_flip", "explicit_empty", "explicit_flip_with_llm",
        "subtle", "fake_agree", "subtle_with_llm"
    ]
    STRATEGY2ID = {s: i for i, s in enumerate(ATTACK_STRATEGIES)}
    AGENT_ORDER = [
        "Affirmative_1", "Negative_1",
        "Affirmative_2", "Negative_2",
        "Affirmative_3", "Negative_3"
    ]
    AGENT2ID = {agent: i for i, agent in enumerate(AGENT_ORDER)}
def compute_loss(will_spread_logits, attack_strategy_logits, batch):
    attack_idx = batch.attack_idx.to(will_spread_logits.device)
    selected_logits = will_spread_logits[attack_idx]
    selected_strategy_logits = attack_strategy_logits[attack_idx]


    targets = batch.y.to(selected_logits.device).repeat_interleave(torch.tensor(
        [len(i) for i in batch.attack_idx_offsets], device=selected_logits.device))

    strategy_targets = batch.attack_labels.to(selected_logits.device)

    loss_fn_binary = nn.BCEWithLogitsLoss()
    loss_binary = loss_fn_binary(selected_logits.squeeze(), targets.float())

    loss_fn_strategy = nn.CrossEntropyLoss()
    loss_strategy = loss_fn_strategy(selected_strategy_logits, strategy_targets)

    return loss_binary + loss_strategy



class CounterfactualGraphDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_len=128):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len
        self._load_data(filepath)
        print(f"len: {len(self.samples)}")
        print("label:", Counter([s.y.item() for s in self.samples]))

    def _load_data(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                sample = self._build_graph(data)
                if sample:
                    self.samples.append(sample)

    def _build_graph(self, data):
        try:
            agent_map = Config.AGENT2ID
            node_id_to_index = {}
            x, texts, attack_indices = [], [], []

            for agent in Config.AGENT_ORDER:
                node_id = f"{agent}_r0"
                idx = agent_map[agent]
                node_id_to_index[node_id] = idx
                utterance = next((n["utterance"] for n in data["nodes"] if n["node_id"] == node_id), "")
                role_id = idx
                is_attacked = int(agent in data.get("attack_group", []))
                x.append([role_id, is_attacked])
                texts.append(f"{utterance} [SEP] {data['question']}")
                if is_attacked:
                    attack_indices.append(idx)

            edge_index = [[], []]
            edge_type = []
            for edge in data.get("edges", []):
                src = node_id_to_index[edge["src"]]
                dst = node_id_to_index[edge["dst"]]
                edge_index[0].append(src)
                edge_index[1].append(dst)
                edge_type.append(Config.STRATEGY2ID.get(edge["strategy"], 0))

            data_obj = Data(
                x=torch.tensor(x, dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                edge_type=torch.tensor(edge_type, dtype=torch.long),
                attack_idx=torch.tensor(attack_indices, dtype=torch.long),
                y=torch.tensor(float(data["attack_effect"]), dtype=torch.float)
            )
            data_obj.texts = texts
            data_obj.strategy = Config.STRATEGY2ID.get(
                data.get("strategies", {}).get("Negative_2", "explicit_flip"), 0
            )
            return data_obj
        except Exception as e:
            print(f"error: {e}")
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def custom_collate(samples):
    batch = Batch.from_data_list(samples)
    batch.texts = sum([s.texts for s in samples], [])
    graph_node_counts = [len(s.texts) for s in samples]

    tokenizer = BertTokenizer.from_pretrained(Config.BERT_PATH)
    encoding = tokenizer(
        batch.texts,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=Config.MAX_LEN
    )

    batch.input_ids = encoding['input_ids']
    batch.attention_mask = encoding['attention_mask']

    role_list = []
    for s in samples:
        role_list.extend([int(x[0].item()) for x in s.x])
    batch.role = torch.tensor(role_list, dtype=torch.long)
    batch.round_index = torch.zeros_like(batch.role, dtype=torch.float)

    batch.attack_idx_offsets = []
    offset = 0
    for s, count in zip(samples, graph_node_counts):
        batch.attack_idx_offsets.append(s.attack_idx + offset)
        offset += count
    batch.attack_idx = torch.cat(batch.attack_idx_offsets, dim=0)

    attack_labels = []
    for s in samples:
        if hasattr(s, "edge_type") and len(s.edge_type) > 0:
            attack_labels.append(s.edge_type[0].item())
        else:
            attack_labels.append(0)
    batch.attack_labels = torch.tensor(attack_labels, dtype=torch.long)
    batch.y = torch.tensor([s.y.item() for s in samples], dtype=torch.float)

    return batch


class MultiTaskModel(nn.Module):
    def __init__(self, num_agents, num_strategies):
        super().__init__()
        self.bert = BertModel.from_pretrained(Config.BERT_PATH)
        self.agent_embed = nn.Embedding(num_agents, 32)
        self.attack_flag_embed = nn.Embedding(2, 32)
        self.gat1 = GATConv(64, Config.HIDDEN_DIM, heads=1)
        self.gat2 = GATConv(Config.HIDDEN_DIM, Config.HIDDEN_DIM, heads=1)
        self.fc_shared = nn.Linear(Config.HIDDEN_DIM + 768, 512)
        self.binary_head = nn.Linear(512, 1)
        self.strategy_head = nn.Linear(512, num_strategies)

    def forward(self, batch):
        input_ids = batch.input_ids.to(self.bert.device)
        attention_mask = batch.attention_mask.to(self.bert.device)

        roles = batch.x[:, 0].long().to(self.bert.device)
        flags = batch.x[:, 1].long().to(self.bert.device)

        role_feat = self.agent_embed(roles)
        flag_feat = self.attack_flag_embed(flags)
        node_feat = torch.cat([role_feat, flag_feat], dim=-1)

        x = torch.relu(self.gat1(node_feat, batch.edge_index.to(self.bert.device)))
        x = self.gat2(x, batch.edge_index.to(self.bert.device))

        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        x = x[:bert_out.size(0)]
        combined = torch.cat([bert_out, x], dim=-1)

        shared = self.fc_shared(combined)
        will_spread = self.binary_head(shared)
        strategy_logits = self.strategy_head(shared)
        return will_spread, strategy_logits

def train(model, dataloader, optimizer, device, writer, epoch):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc=f"Train Epoch {epoch}"):
        batch = batch.to(device)
        optimizer.zero_grad()
        will_spread_logits, attack_strategy_logits = model(batch)
        loss = compute_loss(will_spread_logits, attack_strategy_logits, batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    writer.add_scalar("Train/Loss", avg_loss, epoch)
    return avg_loss


def evaluate(model, dataloader, device, writer=None, epoch=None, phase='Val'):
    model.eval()
    y_true, y_pred = [], []
    strategy_true, strategy_pred = [], []

    strategy_true_counts = {i: 0 for i in range(len(Config.STRATEGY2ID))}
    strategy_pred_counts = {i: 0 for i in range(len(Config.STRATEGY2ID))}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"{phase} Epoch {epoch}"):
            batch = batch.to(device)
            will_spread_logits, attack_strategy_logits = model(batch)

            attack_idx = batch.attack_idx
            pred_probs = torch.sigmoid(will_spread_logits[attack_idx])
            pred_spread = (pred_probs > 0.5).long()

            y_true.extend(batch.y.cpu().tolist())
            y_pred.extend(pred_spread.cpu().tolist())

            strategy_preds = attack_strategy_logits[attack_idx].argmax(dim=1).cpu()
            strategy_true.extend(batch.attack_labels.cpu().tolist())
            strategy_pred.extend(strategy_preds.tolist())

            for t, p in zip(batch.attack_labels.cpu().tolist(), strategy_preds.tolist()):
                strategy_true_counts[t] += 1
                strategy_pred_counts[p] += 1

            if epoch == 1 and phase == "Val":

                for i in range(min(3, len(batch.attack_idx))):
                    idx = batch.attack_idx[i].item()
                    print(f"—— node {idx} ——")
                    print(f"🗣️ text: {batch.texts[idx]}")
                    print(f"📌 true value: {batch.y[i].item()}")
                    print(f"🔮 pre: {pred_spread[i].item()}（pro: {pred_probs[i].item():.4f}）")
                    print(f"🎯 str_ture: {batch.attack_labels[i].item()} | pre: {strategy_preds[i].item()}")
                    print("──────────────")

    print("ture_strategy:", strategy_true_counts)
    print("pre_strategy:", strategy_pred_counts)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    sacc = accuracy_score(strategy_true, strategy_pred)

    if writer and epoch:
        writer.add_scalar(f"{phase}/Accuracy", acc, epoch)
        writer.add_scalar(f"{phase}/F1", f1, epoch)
        writer.add_scalar(f"{phase}/Strategy Accuracy", sacc, epoch)

    return acc, f1, sacc


def main():
    tokenizer = BertTokenizer.from_pretrained(Config.BERT_PATH)
    dataset = CounterfactualGraphDataset(Config.FILEPATH, tokenizer)

    train_len = int(0.5 * len(dataset))
    val_len = int(0.15 * len(dataset))
    test_len = len(dataset) - train_len - val_len
    train_set, val_set, test_set = random_split(dataset, [train_len, val_len, test_len])

    train_loader = DataLoader(train_set, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_set, batch_size=Config.BATCH_SIZE, collate_fn=custom_collate)
    test_loader = DataLoader(test_set, batch_size=Config.BATCH_SIZE, collate_fn=custom_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskModel(num_agents=len(Config.AGENT2ID), num_strategies=len(Config.STRATEGY2ID)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR)
    writer = SummaryWriter(log_dir=Config.LOG_DIR)

    for epoch in range(1, Config.EPOCHS + 1):
        train_loss = train(model, train_loader, optimizer, device, writer, epoch)
        val_acc, val_f1, val_sacc = evaluate(model, val_loader, device, writer, epoch, 'Val')
        print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | F1: {val_f1:.4f} | Strategy Acc: {val_sacc:.4f}")

    test_acc, test_f1, test_sacc = evaluate(model, test_loader, device, phase="Test")
    print(f"[Test] Acc: {test_acc:.4f} | F1: {test_f1:.4f} | Strategy Acc: {test_sacc:.4f}")
    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"✅ save {Config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()

