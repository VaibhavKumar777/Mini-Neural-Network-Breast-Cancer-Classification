import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader,TensorDataset
dataset = load_breast_cancer()

X=dataset.data
y = dataset.target
print(X.shape)
print(y.shape)
print(dataset.feature_names)
print(dataset.target_names)

print("First tumour measurements:")
print(X[0])

print("First tumour's actual label:")
print(y[0])

print("What does that label mean?")
print(dataset.target_names[y[0]])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)#This means 20% of the dataset goes into testing.
#This controls the randomness of the split. makes the random split reproducible. well like a seed 
#Suppose our original dataset has maligant 212 benign 357 and total 569 now  If we randomly split the data, the proportions might differ slightly between training and testing.
#stratify = y tells "Preserve approximately the same proportion of each category in both splits."

#Your 30 features have different numerical ranges. For example, one feature might have values around 0.1, another around 1000.
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# - fit_transform: learns scaling statistics from training data and scales it.
# - transform: applies those same statistics to test data.
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)
train_dataset = TensorDataset(X_train,y_train)
train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_dataset = TensorDataset(X_test,y_test)
test_loader = DataLoader(test_dataset,batch_size=32)


import torch.nn as nn
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30,16),
            nn.ReLU(),
            nn.Linear(16,8),
            nn.ReLU(),
            nn.Linear(8,2))
    def forward(self,x):
        return self.network(x)
model = NeuralNetwork()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

EPOCHS= 100
loss_history = []
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()

        output = model(inputs)
        loss = loss_fn(output,labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions = output.argmax(dim=1)
        correct+=(predictions==labels).sum().item()
        total+= labels.size(0)
    average_loss = total_loss / total
    accuracy = 100*correct/total
    loss_history.append(average_loss)
    print(f"Epoch : {epoch+1}/{EPOCHS}| "
          f"Loss: {average_loss:.4f} | "
          f"Accuracy: {accuracy:.2f}%")
model.eval()

correct = 0
total=0
with torch.no_grad():
    for inputs, labels in test_loader:
        output = model(inputs)
        predictions = output.argmax(dim=1)
        correct+=(predictions==labels).sum().item()
        total+= labels.size(0)
test_accuracy = correct/total *100
print(f"Test Accuracy is: {test_accuracy:.3f}%")

#display some predictions

with torch.no_grad():
    test_outputs = model(X_test)
    predicted_classes = test_outputs.argmax(dim=1)
    for i in range(10):
        predicted = dataset.target_names[predicted_classes[i].item()]
        actual = dataset.target_names[y_test[i].item()]
        print(f"Sample {i+1}: Predicted: {predicted}, Actual: {actual}")
import matplotlib.pyplot as plt
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()
