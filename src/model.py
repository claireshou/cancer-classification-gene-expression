import torch
import torch.nn as nn
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import numpy as np

class GeneClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)
    
def train_one_epoch(model: nn.Module, loss_fn, training_loader: torch.utils.data.DataLoader, epoch_index: int, tb_writer):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    running_loss = 0.
    last_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
        # Every data instance is an input + label pair
        inputs, labels = data

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        outputs: torch.Tensor = model(inputs)

        # Compute the loss and its gradients
        loss = loss_fn(outputs, labels)
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 999:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(training_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.

    return last_loss

def train_epochs (model: nn.Module, train_dataset: tuple[np.ndarray, np.ndarray], valid_dataset: tuple[np.ndarray, np.ndarray], epochs: int = 50):
    # Convert numpy data to Torch
    train_features = torch.from_numpy(train_dataset[0]).to(dtype=torch.float32)
    train_labels = torch.from_numpy(train_dataset[1]).to(dtype=torch.float32)

    train_tensor = torch.utils.data.TensorDataset(train_features, train_labels)
    training_loader = torch.utils.data.DataLoader(dataset = train_tensor, batch_size = 1, shuffle = True)

    valid_features = torch.from_numpy(valid_dataset[0]).to(dtype=torch.float32)
    valid_labels = torch.from_numpy(valid_dataset[1]).to(dtype=torch.float32)

    test_tensor = torch.utils.data.TensorDataset(valid_features, valid_labels) 
    validation_loader = torch.utils.data.DataLoader(dataset = test_tensor, batch_size = 1, shuffle = True)

    # Initializing in a separate cell so we can easily add more epochs to the same run
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter('runs/cmpt310_{}'.format(timestamp))
    epoch_number = 0

    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_vloss = 1_000_000.

    for epoch in range(epochs):
        print('EPOCH {}:'.format(epoch_number + 1))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(model, loss_fn, training_loader, epoch_number, writer)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                vinputs, vlabels = vdata
                voutputs = model(vinputs)
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Log the running loss averaged per batch
        # for both training and validation
        writer.add_scalars('Training vs. Validation Loss',
                        { 'Training' : avg_loss, 'Validation' : avg_vloss },
                        epoch_number + 1)
        writer.flush()

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = 'models/model_{}_{}'.format(timestamp, epoch_number)
            torch.save(model.state_dict(), model_path)

        epoch_number += 1

    return model