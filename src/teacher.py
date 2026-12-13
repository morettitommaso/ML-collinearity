import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherNetwork(nn.Module):

    def __init__(
        self,
        input_dim=20,
        hidden_dim=10,
        output_dim=2,
        sigma_w=1.0,
        sigma_v=1.0,
        seed=42
    ):
        super().__init__()

        torch.manual_seed(seed)

        self.W = nn.Parameter(
            torch.randn(input_dim, hidden_dim) * sigma_w,
            requires_grad=False
        )

        self.V = nn.Parameter(
            torch.randn(hidden_dim, output_dim) * sigma_v,
            requires_grad=False
        )

        self.input_dim = input_dim

    def forward(self, x):

        h = torch.sigmoid(x @ self.W / self.input_dim**0.5)
        logits = h @ self.V / self.V.shape[0]**0.5

        return logits

    def predict_proba(self, x):

        return F.softmax(self.forward(x), dim=1)