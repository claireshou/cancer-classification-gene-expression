import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class GeneClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),

            # ! CLAIRE: setting this to 1 means we get a 'label score', but 2 can't be computed by our loss function
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

def train_one_epoch(model: nn.Module, optimizer, criterion, train_loader, epoch):
    """Train single epoch with optional explanation logging"""
    model.train()
    total_loss = 0
    total_correct = 0
    
    for x, y in train_loader:
        optimizer.zero_grad()
        logits = model(x)

        # ! CLAIRE: this is where the loss function gets angry. argmax won't have gradients, will it?
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += float(loss)
        pred = logits.argmax(dim=-1)
        total_correct += int((pred == y).sum())
    
    # scheduler.step()

    avg_loss = total_loss / len(train_loader.dataset)
    avg_accuracy = total_correct / len(train_loader.dataset)

    #print(f"EPOCH {epoch + 1}: train loss {avg_loss} / accuracy {avg_accuracy}")

    return (avg_loss, avg_accuracy)

def train_epochs (model: nn.Module, optimizer: torch.optim.Optimizer, train_dataset: tuple[np.ndarray, np.ndarray], valid_dataset: tuple[np.ndarray, np.ndarray], epochs: int = 50):
    # Convert numpy data to Torch
    train_features = torch.from_numpy(train_dataset[0]).to(dtype=torch.float32)
    train_labels = torch.from_numpy(train_dataset[1]).to(dtype=torch.float32)

    train_tensor = TensorDataset(train_features, train_labels)
    training_loader = DataLoader(dataset = train_tensor, batch_size = 8, shuffle = True)

    valid_features = torch.from_numpy(valid_dataset[0]).to(dtype=torch.float32)
    valid_labels = torch.from_numpy(valid_dataset[1]).to(dtype=torch.float32)

    test_tensor = TensorDataset(valid_features, valid_labels) 
    validation_loader = DataLoader(dataset = test_tensor, batch_size = 8, shuffle = True)

    loss_fn = torch.nn.BCEWithLogitsLoss()

    train_loss =[]
    train_accuracy = []

    valid_loss = []
    valid_accuracy = []

    all_predictions = []
    all_labels = []

    for epoch in range(epochs):
        #print('EPOCH {}:'.format(epoch_number + 1))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        (avg_loss, avg_accuracy) = train_one_epoch(model, optimizer, loss_fn, training_loader, epoch)
        train_loss.append(avg_loss)
        train_accuracy.append(avg_accuracy)

        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            total_loss = 0
            total_correct = 0

            for x, y in validation_loader:
                logits = model(x)
                loss = loss_fn(logits, y)

                total_loss += float(loss)

                # ! CLAIRE: sorry for the debugslop. If the model has one output, we get a (batch size) x 1 tensor out, so argmax gets us the biggest value of the batch 
                print(logits)

                pred = logits.argmax(dim=-1)

                print(pred, y)

                print()

                total_correct += int((pred == y).sum())

            avg_loss = total_loss / len(validation_loader.dataset)
            avg_accuracy = total_correct / len(validation_loader.dataset)

            valid_loss.append(avg_loss)
            valid_accuracy.append(avg_accuracy)

    return (train_loss, train_accuracy, valid_loss, valid_accuracy)
