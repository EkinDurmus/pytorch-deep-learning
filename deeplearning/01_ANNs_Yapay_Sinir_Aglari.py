"""
Problem tanımı: mnist veri seti ile rakam sınıflandırma projesi
"""
# %% library import
import torch #pytorch kütüphanesi, tensor işlemleri ve derin öğrenme modelleri için kullanılır
import torch.nn as nn #yapay sinir ağı katmanlarını tanımlamak için kullanılır
import torch.optim as optim #optimizasyon algoritmalarını içeren modül
import torchvision #görüntü işleme ve pre-defined modelleri içerir
import torchvision.transforms as transforms #görüntü dönüşümleri yapmak için kullanılır
import matplotlib.pyplot as plt #görselleştirme/grafik çizimi için kullanılır

#cihazın kullanılabilirliğini kontrol etme 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#veri seti yükleme, data loading
def get_data_loaders(batch_size=64): #her iterasyonda işlenecek veri miktarı, batch size
    transform = transforms.Compose([
        transforms.ToTensor(), #görüntüyü tensore çevirir ve 0-255 -> 0-1 aralığında ölçeklendirir
        transforms.Normalize((0.5,),(0.5,)) #pixel değerlerini -1 ile 1 arasında ölçeklendirir
    ])
    #mnist veri setini indirme ve eğitim test kümelerini oluşturma
    train_set = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    #pytorch veri yükleyicisini oluşturma
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

#train_loader, test_loader = get_data_loaders()

#data visualization
def visualize_samples(loader, n):
    images, labels = next(iter(loader)) #ilk batchden görüntü ve etiketleri alalım
    #print(images[0].shape)
    fig, axes = plt.subplots(1,n,figsize=(10,5)) #n farklı görüntü için görselleştirme alanı oluşturma
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap="gray") #görüntüyü gri tonlamalı olarak gösterme
        axes[i].set_title(f"Label: {labels[i].item()}") #görüntüye ait sınıf etiketini başlık olarak yaz
        axes[i].axis("off") #eksenleri gizle
    plt.show()

#visualize_samples(train_loader, 4)

# %% define ann model
#yapay sinir ağı class
class NeuralNetwork(nn.Module): #pytorch'un nn.module sınıfından miras alır
    def __init__(self):
        super(NeuralNetwork, self).__init__()

        self.flatten = nn.Flatten() #elimizde bulunan görüntüleri(2D), vektör haline çevirelim(1D)
        #bunu data visualization içerisinde print(images[0].shape) şeklinde kullanarakta görebiliyoruz.
        #[0] ile ilk fotoğrafı çağırmış oluyoruz. sonuç ([1,28,28]) geliyor. 1->renk kodu, 28ler yükseklik ve genişlik

        self.fc1 = nn.Linear(28*28, 128) #ilk tam bağlı katmanı oluşturur. 784=input size, 128=output size

        self.relu = nn.ReLU() #aktivasyon fonksiyonunu oluşturur

        self.fc2 = nn.Linear(128,64) #ikinci tam bağlı katmanı oluşturur. 128=input size, 64=output size

        self.fc3 = nn.Linear(64,10) #çıktı katmanı oluşturur. 64=input size, 10=output size (etiketlerimiz 0-9)

    def forward(self, x): #forward propagation: ileri yayılım, giriş olarak x = görüntü alsın

        x = self.flatten(x) #initial x=28*28lik bir görüntü ->düzleştir 784 vektör haline getir
        x = self.fc1(x) #birinci bağlı katman
        x = self.relu(x) #aktivasyon fonk
        x = self.fc2(x) #ikinci bağlı katman
        x = self.relu(x) #aktivasyon fonk
        x = self.fc3(x) #output katmanı

        #forward içerisindekileri sırayla çağırmak zorunda değiliz.
        #forward içerisinde aktivasyon fonk ekleyebiliyoruz
        return x #modelimizin çıktısını return edelim

#create model and compile
#model = NeuralNetwork().to(device)

#kayıp fonksiyonu ve optimizasyon algoritmasını belirle
define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(), #multiclass classification problemlerinde loss fonk.
    optim.Adam(model.parameters(), lr=0.001) #adam ile ağırlıkları güncelleme
)
#criterion, optimizer = define_loss_and_optimizer(model)

# %% train
def train_model(model, train_loader, criterion, optimizer, epochs = 10):
    model.train() #modelimizi eğitim moduna alalım
    train_losses = [] #her bir epoch sonucunda elde edilen loss değerlerini saklamak için bir liste

    for epoch in range(epochs): #belirtilen epoch sayısı kadar eğitim yapalım
        total_loss = 0 #toplam kayıp değeri

        for images, labels in train_loader: #tüm eğitim verileri üzerinde iterasyon gerçekleştir
            images, labels = images.to(device), labels.to(device) #verileri cihaza taşı

            optimizer.zero_grad() #gradyanları sıfırla
            predictions = model(images) #modeli uygula, forward propagation
            loss = criterion(predictions, labels) #loss hesaplama -> y_prediction ile y_real
            loss.backward() #geri yayılım yani gradyan hesaplama
            optimizer.step() #ağırlıkları güncelleme

            total_loss = total_loss + loss.item()

        avg_loss = total_loss / len(train_loader) #ortalama kayıp hesaplama
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.3f}")

    #loss graph
    plt.figure()
    plt.plot(range(1, epochs+1), train_losses, marker = "o", linestyle = "-", label= "Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()

#train_model(model, train_loader, criterion, optimizer, epochs=5)
#loss fonksiyonunun giderek azalmasını bekleriz.

# %% test
def test_model(model, test_loader):
    model.eval() #modelimizi değerlendirme moduna al
    correct = 0 #doğru tahmin sayacı
    total = 0 #toplam veri sayacı

    with torch.no_grad(): #gradyan hesaplama gereksiz old. için kapattık
        for images, labels in test_loader: #test veri kümesini döngüye al
            images, labels = images.to(device), labels.to(device) #verileri cihaza taşı
            predictions = model(images)
            _, predicted = torch.max(predictions,1) #en yüksek olasılıklı sınıfın etiketini bul
            total += labels.size(0) #toplam veri sayısını güncelle
            correct += (predicted == labels).sum().item() #doğru tahminleri say
    print(f"Test Accuracy: {100*correct/total:.3f}")

#test_model(model, test_loader)

# %% main
if __name__ == "__main__":
    train_loader, test_loader = get_data_loaders() #veri yükleyicileri al
    visualize_samples(train_loader, 5)
    model = NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader, criterion, optimizer)
    test_model(model, test_loader)