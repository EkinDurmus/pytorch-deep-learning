"""
Problem Tanımı: veri sıkıştırması
veri: FashionMNIST
"""

# %% libraries
from networkx import sigma
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
import numpy as np

# %% veri seti yükleme ve ön işleme
transform = transforms.Compose([transforms.ToTensor()]) # görüntüleri tensore çevir ve [0-1] arasına normalize et

#eğitim ve veri setini indir ve yükle
train_dataset = datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
test_dataset = datasets.FashionMNIST(root="./data", train=False, transform=transform, download=True)

#batch size
batch_size = 128

#eğitim ve veri yükleyicileri oluşturma
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# %%auto encoders geliştirme
class AutoEncoder(nn.Module):
    def __init__(self):
        super(AutoEncoder, self).__init__()

        #encoder
        self.encoder = nn.Sequential(
            nn.Flatten(), #28*28(2D) -> 784 vektör (1D)
            nn.Linear(28*28, 256), #tam bağlı katman: 784-> 256
            nn.ReLU(), #aktivasyon fonk
            nn.Linear(256, 64), #tam bağlı katman: 256->64
            nn.ReLU()
        )
        #decoder
        self.decoder = nn.Sequential(
            nn.Linear(64, 256), #tam bağlı katman
            nn.ReLU(), #aktivasyon fonk
            nn.Linear(256, 28*28), #tam bağlı katman
            nn.Sigmoid(), #sigmoid 0-1 aralığında tutmak için kullanılır
            nn.Unflatten(1, (1,28,28)) #tek boyutlu çıktıyı tekrardan 28*28 yapar
        )
    def forward(self, x):
        encoded = self.encoder(x) #giriş verisini kodlar
        decoded = self.decoder(encoded) #kodlanmış görüntüye dönüştür
        return decoded


# %% callback: early stopping
#eğer loss değeri değişmiyor(öğrenme gerçekleşmiyor) ama epoch sayım hala çoksa o zaman kullanabiliyorum.
class EarlyStopping: #erken durdurma (callback sınıfına ait)
    def __init__(self, patience=5, min_delta = 0.001):
        self.patience =patience  #kaç epoch boyunca gelişme olmazsa durduracağımızı belirten parametre
        self.min_delta = min_delta #kayıptaki min iyileşme miktarı
        self.best_loss = None #en iyi kayıp değerini sakklayacağız
        self.counter = 0 #sabit kalan epoch sayaç (counter)

    def __call__(self, loss):
        if self.best_loss is None or loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0 #gelişme varsa sayacı sıfırla
        else: #gelişme yoksa sayaç arttırılır
            self.counter +=1

        if self.counter >= self.patience: #sabit kalan epoch sayısı patience ı aşarsa -> durur
            return True #trainingi durdur
        
        return False
    
# %% model training

#hyperparameters
epochs = 50 #eğitim tekrar sayısı
learning_rate = 1e-3 #öğrenme oranı (0.001)

#model, loss function ve optimizer tanımlama
model= AutoEncoder() #model tanımlama
criterion = nn.MSELoss() #kayıp fonksiyonu (mean squared error: ortalama kare hata)
optimizer = optim.Adam(model.parameters(), lr = learning_rate) #optimizasyon fonk
early_stopping = EarlyStopping(patience = 3, min_delta = 0.001) #erken durdurma objesi

#eğitim fonksiyonu
def training(model, train_loader, criterion, early_stopping, epochs):
    model.train() #modeli eğitim moduna al
    for epoch in range(epochs):
        total_loss = 0 #epoch başına toplam kayıp
        for inputs, _ in train_loader:
            optimizer.zero_grad() #gradyanları sıfırla
            outputs = model(inputs)
            loss = criterion(outputs, inputs) #gerçek ve tahmini veriler arasındaki kayıp
            loss.backward() #gradyanları hesapla
            optimizer.step() #ağırlıkları güncelle
            total_loss += loss.item() #her bir epoch için toplam loss değeri

        avg_loss = total_loss / len(train_loader) #epoch başına ortalama kayıp hesaplama
        print(f"Epoch {epoch+1}/{epochs}, loss: {avg_loss:.5f}")

        #early stopping
        if early_stopping(avg_loss): #eğer early stopping koşulları sağlanıyorsa
            print(f"Early stopping at epoch {epoch+1}")
            break

training(model, train_loader,criterion, early_stopping, epochs)


# %% model testing

from scipy.ndimage import gaussian_filter

def computs_ssim(img1, img2, sigma=1.5):

    """
    iki görüntü arasındaki benzerliği hesaplar
    """

    C1 = (0.01*225)**2 #ssim sabitlerinden bir tanesi
    C2 = (0.03*255)**2 #diğer bir sabit

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    #görüntülerin ortalamaları
    mu1 = gaussian_filter(img1, sigma) 
    mu2 = gaussian_filter(img2, sigma)

    #
    mu1_sq = mu1**2 #ilk görüntünün ortalamasının karesini aldık 
    mu2_sq = mu2**2 #ikinci görüntünün ortalamasının karesini aldık 
    mu1_mu2 = mu1 * mu2 #iki görüntünün ortalamalarının çarpımı

    sigma1_sq = gaussian_filter(img1**2, sigma) - mu1_sq #varyans hesabı
    sigma2_sq = gaussian_filter(img2**2, sigma) - mu2_sq #varyans hesabı

    #kovaryans hesabı
    sigma12 = gaussian_filter(img1*img2, sigma) - mu1_mu2

    #ssim haritası hesaplama
    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    return np.mean(ssim_map)

def evaluate(model, test_loader, n_images = 10):
    model.eval() #modeli değerlendirme moduna al

    with torch.no_grad(): #gradyan hesaplamayı kapat
        for batch in test_loader:
            inputs, _ = batch
            outputs = model(inputs) #modelin çıktılarını üretiyoruz
            break #sadece bir batch üzerinde test yapıyoruz. Tüm veri setinde de yapabiliriz ama o zaman görselleştirme ve ssim mektriklerini birbirinden ayırmak gerekir.

    inputs = inputs.numpy() #inputları numpy arrayine çevir
    outputs = outputs.numpy() #outputları numpy arrayine çevir

    fig, axes = plt.subplots(2, n_images, figsize = (n_images, 3)) #görselleştirme için subplot oluşturma
    fig.suptitle("FashionMNIST Reconstruction")
    ssim_scores = [] #ssim skorlarını saklamak için liste

    for i in range(n_images):
        img1 = np.squeeze(inputs[i]) #orijinal görüntüyü sıkıştır
        img2 = np.squeeze(outputs[i]) #yeniden oluşturulmuş görüntüleri sıkıştır

        ssim_score = computs_ssim(img1, img2) #ssim score yani benzerlik hesapla
        ssim_scores.append(ssim_score) #ssim skorunu listeye ekle

        axes[0,i].imshow(img1, cmap = "gray")
        axes[0,i].axis("off")
        axes[1,i].imshow(img2, cmap = "gray")
        axes[1,i].axis("off")

    axes[0,0].set_title("Original")
    axes[1,0].set_title("Decoded image")
    plt.show()

    avg_ssim = np.mean(ssim_scores) #ssim skorlarının ortalamasını al
    print(f"Average SSIM score: {avg_ssim}")

evaluate(model, test_loader, n_images = 10)
