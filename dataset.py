from torch.utils.data import Dataset
from torchvision import datasets
from torchvision import transforms



class MyDataset(Dataset):

    def __init__(self):

        mnist = datasets.MNIST(
            root = "./data",
            train=True,
            download=True
        )

        self.images = mnist.data
        self.labels = mnist.targets


    def __len__(self):

        return len(self.images)
    

    def __getitem__(self, idx):
        image = self.images[idx].float() / 255.0
        label = self.labels[idx]

        image = image.unsqueeze(0)

        return image, label