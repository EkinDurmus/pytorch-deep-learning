"""
GANs: birbirine karşı çalışan iki yapay sinir ağı kullanılarak eğitilir. Veri üretme
images generation: MNIST veri seti
"""

# %%libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# %% veri seti hazırlama
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 128 #mini batch boyutu
image_size = 28*28 #görüntü boyutu

transforms = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,)) #normalizasyon -> -1 ile 1 arasında sıkıştır
])

#MNIST veri setini yükleme
dataset = datasets.MNIST(root = "./data", train=True, transform=transforms, download=True)

#veri setini batchler halinde yükle
DataLoader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# %% Discriminator oluştur

class Discriminator(nn.Module): #ayırt edici: generatorın üretmiş olduğu görüntülerin gerçek mi yoksa sahte mi olduğunu anlamaya çalışacak
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size, 1024), #input: image_size, output: 1024 yani nöron sayısı (bu layerın)
            nn.LeakyReLU(0.2), #aktivasyon fonk ve 0.2lik negatif eğim
            nn.Linear(1024, 512), #öncekinin outputu şimdikinin inputu
            nn.LeakyReLU(0.2), 
            nn.Linear(512, 256), #512den 256 düğüme
            nn.LeakyReLU(0.2),
            nn.Linear(256,1), #256dan tek bir çıktı gerçek mi sahte mi
            nn.Sigmoid() #çıktıyı 0-1 arasına getirir
        )

    def forward(self, img):
        return self.model(img.view(-1, image_size)) #görüntüyü düzleştirerek modele ver

# %% generator oluştur

class Generator(nn.Module): #görüntü(28*28) oluşturmak
    def __init__(self, z_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(z_dim, 256), #girişten 256 düğüme tam bağlı katman
            nn.ReLU(),
            nn.Linear(256, 512), #256dan 512 düğüme
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, image_size), #1024ten 784e çevrim
            nn.Tanh() #çıkış aktivasyon fonk
        )

    def forward(self,x):
        return self.model(x).view(-1,1,28,28) #çıktıyı 28*28lik görüntüye çevirir

# %% gan training

#hyperparameters
learning_rate = 0.0002
z_dim = 100 #rastgele gürültülü vektör boyutu (noise görüntüsü)
epochs = 100 #eğitim döngü sayısı

#model başlatma : generator ve discriminator tanımla
generator = Generator(z_dim).to(device)
discriminator = Discriminator().to(device)

#kayıp fonk ve optimizasyon algoritmalarının tanımlanması
criterion = nn.BCELoss() #binary cross entropy
g_optimizer = optim.Adam(generator.parameters(), lr = learning_rate, betas = (0.5, 0.999)) #generator optimizer
d_optimizer = optim.Adam(discriminator.parameters(), lr = learning_rate, betas = (0.5, 0.999)) #discriminator optimizer

#eğitim döngüsünün başlatılması
for epoch in range(epochs):
    for i, (real_imgs, _)in enumerate(DataLoader): #görüntülerin yüklenmesi
        real_imgs = real_imgs.to(device)
        current_batch_size = real_imgs.size(0) #mevcut batchin boyutunu al
        real_labels = torch.ones(current_batch_size, 1).to(device) #gerçek görüntüleri 1 olarak etiketle
        fake_labels = torch.zeros(current_batch_size, 1).to(device) #fake görüntüleri -1 olarak etiketle

        #discriminator eğitimi
        z = torch.randn(current_batch_size, z_dim).to(device) #rastgele gürültü üret
        fake_imgs = generator(z) #generator ile sahte görüntü oluştur
        real_loss = criterion(discriminator(real_imgs), real_labels) #gerçek görüntü kaybı
        fake_loss = criterion(discriminator(fake_imgs.detach()), fake_labels) #sahte görüntülerin kaybı
        d_loss = real_loss + fake_loss #toplam discriminator kaybı

        d_optimizer.zero_grad() #gradyanları sıfırla
        d_loss.backward() #geriye yayılım
        d_optimizer.step() #parametreleri güncelle

        #generator eğitilmesi
        #generatorın amacı discrimatorı kandırmak, bunun içinde loss hesaplıyoruz
        g_loss = criterion(discriminator(fake_imgs), real_labels) #generator kaybı
        g_optimizer.zero_grad() #gradyanları sıfırla
        g_loss.backward() #geriye yayılım
        g_optimizer.step() #parametreleri güncelle

    print(f"Epoch {epoch+1}/{epochs} d_loss: {d_loss.item():.3f}, g_loss: {g_loss.item():.3f}")

# %% model testing and performance evalution

#rastgele gürültü ile görüntü oluşturma
generator.eval()
with torch.no_grad():
    z = torch.rand(16, z_dim).to(device) #16 adet rastgele gürültü oluştur
    sample_imgs = generator(z).cpu() #generator ile sahte görüntü oluşturma
    grid_img = make_grid(sample_imgs, nrow=4, normalize=True).numpy()
    grid = np.transpose(grid_img, (1, 2, 0))#görüntüleri ızgara görünümünde düzenle
    plt.imshow(grid)
    plt.show()
