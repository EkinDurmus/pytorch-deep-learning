"""
transfer learning: çiçeklerin sınıflandırılması 102 farklı etiketten oluşan bir sınıflandırma
mobilenet ile transfer learning
"""

# %% libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from torch.utils.data import DataLoader
from tqdm import tqdm #eğitim sürecini izlemek için kullandığımız bir ilerleme çubuğu
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# %% veri yükleme ve data augmentation

#cihaz seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#veri dönüşümü
#1)klasik dönüşümler: normalizasyon, tensör dönüşümü
#2)mobilenet e uygun giriş boyutunun ayarlanması
#3)data augmentation

transform_train = transforms.Compose([
    transforms.Resize((224,224)), #mobilenet input size yazıyoruz
    transforms.RandomHorizontalFlip(), #görüntüleri yatay çevirerek veri arttırımı 
    transforms.RandomRotation(10), #görüntüleri rastgele 10 dereceye kadar dondurur
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), #renk varyasyonları
    transforms.ToTensor(), #görüntüleri tensore çevir
    transforms.Normalize(((0.5,0.5,0.5)), (0.5,0.5,0.5)) #piksel değerlerini normalize ediyoruz
])

transform_test = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(((0.5,0.5,0.5)), (0.5,0.5,0.5))
    #test veri setinde data augmentation YAPILMAZ!
])

#oxford flowers 102 veri seti yükleme
train_dataset = datasets.Flowers102(root = "./data", split="train", transform=transform_train, download=True)
test_dataset = datasets.Flowers102(root="./data", split="val", transform=transform_test, download=True)

#rastgele 5 örnek seçimi
indices = torch.randint(len(train_dataset), (5,))
samples = [train_dataset[i] for i in indices]

#görselleştirme
fig, axes = plt.subplots(1,5,figsize = (15,5))
for i, (image, label) in enumerate(samples):
    image = image.numpy().transpose((1,2,0)) #tensorü görüntü formatına dönüştür
    image = (image * 0.5) + 0.5 #normalizasyon tersi, yazmazsak arka plandan ayırarak veriyor görüntüyü
    axes[i].imshow(image)
    axes[i].set_title(f"Label: {label}")
    axes[i].axis("off")
plt.show()

#data loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# %%transfer learning tanımlama ve fine tuning ve model kaydetme

#mobilenet v2 yükleme
model = models.mobilenet_v2(pretrained = True) # pretrained = True önceden eğitilmiş ağırlıkları kullan

#sınıflandırma katmanı ekleme
num_ftrs = model.classifier[1].in_features #mevcut sınıflandırıcının giriş özelliklerini alıyoruz
model.classifier[1] = nn.Linear(num_ftrs, 102) #son katmanı oxford flower 102 için değiştir
model = model.to(device)

#loss fonk ve optimizer tanımlama
criterion = nn.CrossEntropyLoss() #çok sınıflı sınıflandırma için çapraz entropi kullanıyoruz
optimizer = optim.Adam(model.classifier[1].parameters(), lr = 0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

#model training
epochs = 3
for epoch in tqdm(range(epochs)):
    model.train() #modeli eğitim moduna alalım
    running_loss = 0.0 #toplam kayıp değeri
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad() #önceki gradyanları sıfırla
        outputs = model(images) #model ile tahmin yapıyoruz
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()
    print(f"Epoch {epoch+1}, loss: {running_loss/len(train_loader):.4f}") #epoch sonunda ortalama kaybı yazdırıyoruz

    
#modeli kaydetme
torch.save(model.state_dict(), "mobilenet_flowers102.pth")

# %% test ve değerlendirme

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

#confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12,12))
sns.heatmap(cm, annot = False, cmap = "Blues")
plt.xlabel("Predicted")
plt.ylabel("Real")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(all_labels, all_preds))
# %%
