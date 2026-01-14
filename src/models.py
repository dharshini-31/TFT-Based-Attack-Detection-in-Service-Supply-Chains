import torch
import torch.nn as nn

class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu1 = nn.ELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(input_size, output_size)
        self.sigmoid = nn.Sigmoid()
        self.ln = nn.LayerNorm(output_size)

    def forward(self, x):
        residual = self.gate(x)
        x = self.fc1(x)
        x = self.elu1(x)
        x = self.fc2(x)
        x = self.dropout(x)
        gated = self.sigmoid(residual) * x 
        return self.ln(gated + residual) # Simple residual connection for now

class TemporalFusionTransformer(nn.Module):
    def __init__(self, num_static, num_known_time, num_observed_time, hidden_size=64, output_size=1):
        super().__init__()
        # Simplified TFT structure for demonstration
        self.input_embedding = nn.Linear(num_static + num_known_time + num_observed_time, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.grn = GatedResidualNetwork(hidden_size, hidden_size, hidden_size)
        self.head = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        x = self.input_embedding(x)
        x, _ = self.lstm(x)
        x = self.grn(x)
        # Taking the last time step for classification
        x = x[:, -1, :] 
        x = self.head(x)
        return self.sigmoid(x)

# Baselines will be implemented using sklearn/xgboost in the main script or a separate class
