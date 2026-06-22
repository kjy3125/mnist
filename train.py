import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from dataloader import get_dataloader
from model import CNN


def train(model, train_loader, criterion, optimizer, device, epoch):
    model.train()

    total_loss = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    return avg_loss


def eval(model, val_loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad() :
        for images, labels in tqdm(val_loader, desc = "Val"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            _, predicted = torch.max(outputs, dim = 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    eval_loss = total_loss / len(val_loader)
    accuracy = correct / total

    return eval_loss, accuracy


def test(model, test_loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    return accuracy

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloader(batch_size=32)

    model = CNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001)

    epochs = 10

    for epoch in range(epochs):
        train_loss = train(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc = eval(model, val_loader, criterion, device)

        print(
            f"Epoch [{epoch+1}/{epochs}] " f"| Train Loss: {train_loss:.4f} "  f"| Val Loss: {val_loss:.4f} " f"| Val Acc: {val_acc:.4f}"
        )

    test_acc = test(model, test_loader, device)
    print(f"Test Accuracy: {test_acc:.4f}")

    torch.save(model.state_dict(), "mnist_cnn.pth")

if __name__ == "__main__":
    main()