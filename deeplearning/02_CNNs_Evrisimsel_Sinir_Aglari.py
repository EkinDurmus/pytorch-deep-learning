"""
Problem Tanımı: CIFAR10 veri seti sınıflandırma projesi
"""
# %% import libraries
import torch #pytorch
import torch.nn as nn # sinir ağı katmanları için
import torch.optim as optim #optimizasyon algoritması için
import torchvision #görüntü işleme için
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#load dataset
def get_data_loaders(batch_size = 64): #batch size her iterasyonda işlenecek veri sayısı
    transform = transforms.Compose([
        transforms.ToTensor(), #görüntüyü tensor'e çevir
        transforms.Normalize(((0.5, 0.5, 0.5)), (0.5, 0.5, 0.5,)) #3 tane 0.5 olmasının sebebi renk kanalları. rgb kanallarını normalize et
    ])

    #CIFAR10 veri setini indir ve eğitim test veri setini oluştur
    train_set = torchvision.datasets.CIFAR10(root="./data", train=True, download=True,transform=transform)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True,transform=transform)

    #dataLoader
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

# %% visualize dataset

def imshow(img):
    #verileri normalize etmeden önce geri dönüştür
    img = img / 2 + 0.5 #normalize işleminin tersi
    np_img = img.numpy() #tensordan numpy arraye döndür
    plt.imshow(np.transpose(np_img, (1,2,0))) #3 kanal için renkleri doğru şekilde gösterme
    plt.show()

def get_sample_images(train_loader): #veri kümesinden örnek görselleri almak için kullanılan fonksiyon
    
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    return images, labels

def visualize(n):
    #train_loader, test_loader = get_data_loaders() #görselleştirme yapmak istediğimizden burda yazdık ancak amacımız görselleştirme 
    #yapmak olmadığından ileride farklı yerde yazıcaz.

#n tane veri görselleştirme
    images, labels = get_sample_images(train_loader)
    plt.figure()
    for i in range(n):
        plt.subplot(1, n ,i+1)
        imshow(images[i]) #görselleştir
        plt.title(f"Label: {labels[i].item()}")
        plt.axis("off")
plt.show()

#visualize(3)
# %% build CNN model

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1) # sırasıyla parametreler: in_channels=rgb 3, out_channels filtre sayısı, kernel_size 3x3
        self.relu = nn.ReLU() #aktivasyon fonk
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) #2x2 boyutunda pooling katmanı
        self.conv2 = nn.Conv2d(32,64,kernel_size=3, padding=1) #64 filtreli 2.convolution layer
        self.dropout = nn.Dropout(0.2) #dropout %20 oranında çalışır
        self.fc1 = nn.Linear(64*8*8, 128) #fully connected layer giriş = 4096, output = 128
        self.fc2 = nn.Linear(128, 10) #output layer #64x8x8i hesaplamıştık. 128 outputu biz seçiyoruz. CIFAR10 ile çalıştığımızdan etiket sayısına 10 dedik

        #image 3x32x32 -> conv(32) -> relu(32) -> pool(16)
        #conv(16) -> relu(16) -> pool(8) -> image = 8x8 
        #bu hesaplamayı yapabilmek önemli

    def forward(self, x):
        """
        image 3x32x32-> conv(32) -> relu(32) -> pool(16)
        conv(16) -> relu(16) -> pool(8) -> image = 8x8
        flatten
        fc1 -> relu -> dropout
        fc2 -> output
        """
        x = self.pool(self.relu(self.conv1(x))) #ilk convolution blok
        x = self.pool(self.relu(self.conv2(x))) #ikinci convolution blok
        x = x.view(-1, 64*8*8) #flatten
        x = self.dropout(self.relu(self.fc1(x))) #fully connected layer
        x = self.fc2(x) #output
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#model= CNN().to(device)

#define loss function and optimizer
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(), #multiclass classification problem
    optim.SGD(model.parameters(), lr = 0.001, momentum=0.9) #SGD=stochastic gradient descent. Momentum, SGD'de hız kazandırır ve 
    #yerel min'lere takılmayı önlemek amacıyla kullanırız.
    #Böylece SGD global max'ları yakalamaya çalışır.
    #lr = learning rate
)

# %% train

def train_model(model, train_loader, criterion, optimizer, epochs = 5):
    model.train() #modeli eğitim moduna alalım
    train_losses = [] # loss değerlerini saklamak için bir liste oluştur

    for epoch in range(epochs): #for döngüsü oluştur belirtilen epoch sayısı kadar
        total_loss = 0 #toplam loss değerini saklamak için total_loss
        for images, labels in train_loader: #for döngüsü tüm eğitim veri setini taramak için
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad() #gradyanları sıfırlamak
            outputs = model(images) #forward pro. (prediction) output = etiket, label, class
            loss = criterion(outputs, labels) #loss değeri hesapla
            loss.backward() #geri yayılım(gradyan hesaplama)
            optimizer.step() #öğrenme = parametre yani ağırlık güncelleme

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader) #ortalama kayıp hesaplama
        train_losses.append(avg_loss)
        print(f"Epoch: {epoch+1}/{epochs}, Loss: {avg_loss:.5f}")

    #kayıp(loss) grafiği
    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses, marker = "o", linestyle = "-", label = "Train loss")
    plt.xlabel("Epochs")
    plt.ylabel("loss")
    plt.title("Training loss")
    plt.legend()
    plt.show()

train_loader, test_loader = get_data_loaders()
#model = CNN().to(device)
#criterion, optimizer = define_loss_and_optimizer(model)
#train_model(model, train_loader, criterion, optimizer, epochs = 10) #epoch 10 değeri aslında küçük bir değer ama eğitim için yeterli

# %% test
def test_model(model, test_loader, dataset_type):
    model.eval() #değerlendirme modu
    correct = 0 # doğru tahmin sayacı
    total = 0 #toplam veri sayacı

    with torch.no_grad(): #gradyan hesaplamasını kapat
        for images, labels in test_loader: #test veri setini kullanarak değerlendirme
            images, labels = images.to(device), labels.to(device) 

            outputs = model(images) #prediction
            _, predicted = torch.max(outputs, 1) #en yüksek olasılıklı sınıfı seç
            total += labels.size(0) #toplam veri sayısı
            correct += (predicted == labels).sum().item() #doğru tahminleri say

    print(f"{dataset_type} accuracy: {100 * correct / total} %") #doğruluk oranını ekrana yazdır

#test_model(model, test_loader, dataset_type= "test") #test accuracy. 63.21 %
#test_model(model, train_loader, dataset_type= "training") #training accuracy: 65.716 %
#test accuracy ve training accuracy arasındaki fark %3-5 aralığından fazla olmamalı. training accuracy>test accuracy ise overfeeding(aşırı öğrenme),
#tam tersi ise underfeeding(öğrenememe) yaşanır

# %% main

if __name__ == "__main__":

    #veri seti yükleme
    train_loader, test_loader = get_data_loaders()

    #görselleştirme
    visualize(10)

    #training
    model = CNN().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model,train_loader,criterion, optimizer, epochs = 10)

    #test
    test_model(model, test_loader, dataset_type= "test") 
    test_model(model, train_loader, dataset_type= "training")
# %%
