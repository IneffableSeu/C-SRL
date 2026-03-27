import torch.nn as nn#
import torch
from transformers import BertTokenizer, BertModel
class StrategyMultiTaskModel(nn.Module):
    def __init__(self, num_agents):
        super().__init__()
        self.bert = BertModel.from_pretrained("../model/bert-uncased")
        self.role_emb = nn.Embedding(3, 16)
        self.fc = nn.Sequential(
            nn.Linear(768 + 16 + 1, 128),
            nn.ReLU()
        )
        self.agent_head = nn.Linear(128, num_agents)  # 多标签输出
        self.binary_head = nn.Linear(128, 1)          # 二分类输出

    def forward(self, input_ids, attention_mask, role, round_index):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        role_emb = self.role_emb(role)
        combined = torch.cat([bert_out, role_emb, round_index.unsqueeze(1)], dim=1)
        features = self.fc(combined)
        agent_out = self.agent_head(features)           # shape [B, num_agents]
        binary_out = self.binary_head(features).squeeze(1)  # shape [B]
        return agent_out, binary_out
