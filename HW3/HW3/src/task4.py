import torchvision
import torch
from torchvision import datasets
from torch.utils.data import DataLoader
import numpy as np
import torchvision.transforms as transforms

import matplotlib.pyplot as plt

# This is a convenient data reader.
categories = ['airplane', 'automobile', 'bird', 'cat', 'deer',
              'dog', 'frog', 'horse', 'ship', 'truck']

#for normalization:
transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

#### ---- You can change the two lines below to get your own data loaded
train_data = datasets.CIFAR10('./data/cifar-10-batches-py', download=True, train = True, transform=transform)
validation_data = datasets.CIFAR10('./data/cifar-10-batches-py', download=True,  train = False, transform=transform)

image, label = train_data[0]
print(image.shape)  # Should print torch.Size([3, 32, 32])


# This samples the 12-th image from the dataset.
# Try changing the index below to see different images in the dataset.
image, category = train_data[14]

#transpose and denormalize so it looks normal
image_np = image.permute(1, 2, 0).numpy()
image_np = image_np / 2 + 0.5

# Display the image and its label.
plt.figure(figsize=(3,3))
plt.title('This is a %s' % categories[category])
plt.imshow(image_np); plt.grid('off');plt.axis('off')
plt.show()

#### ---- Create your dataloaders here. Read about pytorch DataLoader class.
batch_size = 128


# It additionally has utilities for threaded and multi-parallel data loading.
trainLoader = DataLoader(train_data, batch_size = batch_size,
                         shuffle = True, num_workers = 0)
valLoader = DataLoader(validation_data, batch_size = batch_size,
                       shuffle = False, num_workers = 0)

#normalize data:
# trainLoader, valLoader = trainLoader / 255.0, valLoader / 255.0

#### ---- Defining the model and few other hyperparameters

# Defining the model.
from tqdm import tqdm as tqdm
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

learningRate = 1e-2  # Single learning rate for this lab.

# LeNet is French for The Network, and is taken from Yann Lecun's 1998 paper
# on digit classification http://yann.lecun.com/exdb/lenet/
# This was also a network with just two convolutional layers.
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()

        # Convolutional layers.
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)

        # Linear layers.
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # Conv1 + ReLU + MaxPooling.
        out = F.relu(self.conv1(x))
        out = F.max_pool2d(out, 2)

        # Conv2 + ReLU + MaPooling.
        out = F.relu(self.conv2(out))
        out = F.max_pool2d(out, 2)

        # This flattens the output of the previous layer into a vector.
        out = out.view(out.size(0), -1)
        # Linear layer + ReLU.
        out = F.relu(self.fc1(out))
        # Another linear layer + ReLU.
        out = F.relu(self.fc2(out))
        # A final linear layer at the end.
        out = self.fc3(out)

        # We will not add nn.LogSoftmax here because nn.CrossEntropy has it.
        # Read the documentation for nn.CrossEntropy.

        return out


# Definition of our network.
classifier = LeNet()

#Definition of our loss.
criterion = nn.CrossEntropyLoss()

# Definition of optimization strategy.
# This optimizer has access to all the parameters in the model.
#
# It can zero all the parameters by doing:
#                                  optimizer.zero_grad()
#
# It can perform an SGD optimization update step in the direction of
# the gradients for each parameters by doing:
#                                  optimizer.step()
#
optimizer = optim.SGD(classifier.parameters(), lr = learningRate)


def train_model(classifier, criterion, optimizer,
                trainLoader, valLoader, n_epochs = 10):
    for epoch in range(n_epochs):  # loop over the dataset multiple times

        running_loss = 0.0
        for i, data in enumerate(trainLoader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = classifier(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 200 == 199:    # print every 200 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 200:.3f}')
                running_loss = 0.0

    print('Finished Training')

    pass


# Call  your training function 
train_model(classifier, criterion, optimizer,
            trainLoader, valLoader, n_epochs = 10)


dataiter = iter(valLoader) #iterate through test data
images, labels = next(dataiter)

# print images
# plt.imshow(torchvision.utils.make_grid(images))
print('GroundTruth: ', ' '.join(f'{categories[labels[j]]:5s}' for j in range(4)))

outputs = classifier(images)
_, predicted = torch.max(outputs, 1)

print('Predicted: ', ' '.join(f'{categories[predicted[j]]:5s}'
                              for j in range(4)))

correct = 0
total = 0
# since we're not training, we don't need to calculate the gradients for our outputs
with torch.no_grad():
    for data in valLoader:
        images, labels = data
        # calculate outputs by running images through the network
        outputs = classifier(images)
        # the class with the highest energy is what we choose as prediction
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the validation images: {100 * correct // total} %')

#Citaton: lots of code taken and adjusted from https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
#Citation: Learning Multiple Layers of Features from Tiny Images, Alex Krizhevsky, 2009.