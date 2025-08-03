import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307, ), (0.3081, )) ## Mnist normalization
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=False,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=False,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

example = enumerate(train_loader)
batch_index, (example_data, example_target) = next(example)

print("Batch Shape:", example_data.shape)
print("Labels", example_target[:10])


class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        
        # Layers defining
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        X = x.view(-1, 28*28)  # Flatten the input
        # Apply activation function
        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        # Output layer with no activation function
        X = self.fc3(X)
        return X
    
# Define the loss function and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(NeuralNet().parameters(), lr=0.1e-5)
total_params = sum(p.numel() for p in NeuralNet().parameters() if p.requires_grad)
print("\nTotal trainable parameters:", total_params)

def train(model, dataloader, loss_fn, optimizder, device):
    model.train()
    
    total_loss = 0
    for batch_idx, (data, targets) in enumerate(dataloader):
        data, targets = data.to(device), targets.to(device)
        
        # Forward pass
        outputs = model(data)
        
        # Loss calculation
        loss = loss_fn(outputs, targets)
        total_loss += loss.item()
        
        # Reset gradients
        optimizder.zero_grad()
        
        # Backward pass
        loss.backward()
        
        # Update weights
        optimizder.step()
        
        if batch_idx % 100 == 0:
             print(f"Batch {batch_idx}/{len(dataloader)} - Loss: {loss.item():.4f}")
             
    average_loss = total_loss / len(dataloader)
    print(f"Average Loss: {average_loss:.4f}")
    
def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    
    with torch.no_grad():
        for data, targets in dataloader:
            data, targets = data.to(device), targets.to(device)
            
            outputs = model(data)
            loss = loss_fn(outputs, targets)
            total_loss += loss.item()
            
            # Get predictions
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    average_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    print(f"Average Loss: {average_loss:.4f}, Accuracy: {accuracy:.2f}%")

    
epochs = 5

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    model = NeuralNet().to(device)
    train(model, train_loader, loss_fn, optimizer, device)
    evaluate(model, test_loader, loss_fn, device)