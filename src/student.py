import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class StudentNetwork(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=10,
        output_dim=2,
        seed=None
    ):
        super().__init__()

        if seed is not None:
            torch.manual_seed(seed)

        self.W = nn.Parameter(
            torch.randn(input_dim, hidden_dim)
        )

        self.V = nn.Parameter(
            torch.randn(hidden_dim, output_dim)
        )

        self.input_dim = input_dim

    def forward(self, x):

        h = torch.sigmoid(x @ self.W / self.input_dim**0.5) # hidden
        logits = h @ self.V / self.V.shape[0]**0.5 # readout
 
        return logits

    def predict_proba(self, x):
        return F.softmax(self.forward(x), dim=1)

def train_student(
    student,
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=0.001,
    batch_size=32,
    weight_decay=0.0001,
    epochs=100,
    seed=None
):

    if seed is not None:
        torch.manual_seed(seed)

    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    criterion = nn.KLDivLoss(reduction="batchmean")

    n = len(X_train)

    for epoch in range(epochs):

        student.train()
        indices = torch.randperm(n)

        for start in range(0, n, batch_size):

            batch_idx = indices[start:start + batch_size]

            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]

            logits = student(X_batch)

            loss = criterion(
                F.log_softmax(logits, dim=1),
                y_batch
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    student.eval()

    with torch.no_grad():

        train_logits = student(X_train)
        val_logits = student(X_val)

        train_loss = criterion(
            F.log_softmax(train_logits, dim=1),
            y_train
        ).item()

        val_loss = criterion(
            F.log_softmax(val_logits, dim=1),
            y_val
        ).item()

        # teacher-student agreement
        train_agreement = (
            train_logits.argmax(dim=1) ==
            y_train.argmax(dim=1)
        ).float().mean().item()

        val_agreement = (
            val_logits.argmax(dim=1) ==
            y_val.argmax(dim=1)
        ).float().mean().item()

        gen_gap = val_loss - train_loss

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_agreement": train_agreement,
        "val_agreement": val_agreement,
        "generalization_gap": gen_gap
    }