"""
RNNs: tekrarlayan sinir ağları, zaman serilerinde kullanılır
Problem Tanımı: Bir dalga üzerinde tahmin yapmak. (yine hazır veri seti alabilirdik ama bu sefer kendimiz yapacağız)
"""
# %% veri oluşturma & görselleştirme
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

def generate_data(seq_length = 50, num_samples = 1000):
    """
    örnek: 3lü paket
    sequence: [2,3,4]
    target: [5] gibi çalışması lazım
    """
    X = np.linspace(0,100,num_samples) #0-100 arası num_samples kadar veri oluşturur
    y = np.sin(X)
    sequence = [] #giriş dizilerini saklamak için
    targets = [] #hedef değerleri saklamak için

    for i in range(len(X) - seq_length):
        sequence.append(y[i:i+seq_length]) #input
        targets.append(y[i + seq_length]) #input dizisinden sonra gelen değer

        #veriyi görselleştirme
    plt.figure(figsize=(8,4))
    plt.plot(X,y,label='sin(t)', color='b', linewidth=2)
    plt.title('Sinüs Dalga Grafiği')
    plt.xlabel('Zaman(radyan)')
    plt.ylabel('Genlik')
    plt.legend()
    plt.grid(True)
    plt.show()

    return np.array(sequence), np.array(targets)

sequence, targets = generate_data()



# %% rnn modelini oluştur
class RNN(nn.Module):
    def __init__(self, input_size,hidden_size, output_size, num_layers=1):
        """
        RNN -> linear (output)
        """
        super(RNN, self).__init__()
        #input_size: giriş boyutu
        #hidden_size: rnn gizli katman cell sayısı
        #num_layers: rnn layer sayısı
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first= True) #RNN layer
        #output_size: çıktı boyutu
        self.fc = nn.Linear(hidden_size, output_size) #fully connected layer: output

    def forward(self, x):
        out, _ = self.rnn(x) #rnn'e girdiyi ver, çıktıyı al
        out = self.fc(out[:,-1,:]) #son zaman adımındaki çıktıyı al ve fc layera bağla
        return out

model = RNN(1,16,1,1)

# %% rnn training
#hyperparameters
seq_length = 50 #input dizisinin boyutu
input_size = 1 #input dizisinin boyutu
hidden_size = 16 #rnn'in gizli katmandaki düğüm sayısı
output_size = 1 #output boyutu ya da tahmin edilen değer
num_layers = 1 #rnn katman sayısı
epochs = 20 #modelin kaç kez tüm veri seti üzerinde eğitileceği
batch_size = 32 # her bir eğitim adımında kaç örneğin kullanılacağı
learning_rate = 0.001 #optimizasyon algoritması için öğrenme oranı ya da hızı

#veriyi hazırlama
X, y = generate_data(seq_length)
#veri setini kendimiz oluşturduğumuz için tensor'e çevirmemiz gerek
#pytorch tensorune çevir ve boyut ekle
X = torch.tensor(X, dtype = torch.float32).unsqueeze(-1) #unsqueeze ile yeni bir boyut ekliyoruz (syntaxsal)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

dataset = torch.utils.data.TensorDataset(X,y) #pytorch dataset oluşturma
dataLoader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True) #veri yükleyici oluştur

#modeli tanımla
model = RNN(input_size, hidden_size, output_size, num_layers)
criterion = nn.MSELoss() #loss func: mean square error - ortalama kare hata
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) #optimizasyon= adaptive momentum

for epoch in range(epochs):
    for batch_x, batch_y in dataLoader:
        optimizer.zero_grad() #gradyanları sıfırla
        pred_y = model(batch_x) #modelden tahmini al
        loss = criterion(pred_y, batch_y) #model tahmini ile gerçekte olanı karşılaştır ve loss hesapla
        loss.backward() #geri yayılım ile gradyanları hesapla
        optimizer.step() #ağırlıkları güncelle
    print(f"Epoch: {epoch+1}/{epochs}, loss: {loss.item():.4f}")


# %% rnn test and evalution

#test için veri oluştur
X_test = np.linspace(100,110, seq_length).reshape(1,-1) #ilk test verisi
y_test = np.sin(X_test) #test verilerinin gerçek değeri

X_test2 = np.linspace(120,130,seq_length).reshape(1,-1) #ikinci test verisi
y_test2 = np.sin(X_test2)

#numpy'dan tensore çevirme
X_test = torch.tensor(y_test, dtype = torch.float32).unsqueeze(-1)
X_test2 = torch.tensor(y_test2, dtype = torch.float32).unsqueeze(-1)

#modeli kullanarak prediction yap
model.eval()
prediction1 = model(X_test).detach().numpy() #ilk test verisi için tahmin
prediction2 = model(X_test2).detach().numpy()

#sonuçları görselleştir
plt.figure()
plt.plot(np.linspace(0,100,len(y)), y, marker = "o", label = "Training dataset")
plt.plot(X_test.numpy().flatten(), marker = "o", label = "Test 1")
plt.plot(X_test2.numpy().flatten(), marker = "o", label = "Test 2")

plt.plot(np.arange(seq_length, seq_length+1), prediction1.flatten(), "ro", label = "Prediction 1")
plt.plot(np.arange(seq_length, seq_length+1), prediction2.flatten(), "ro", label = "Prediction 2")
plt.legend()
plt.show()
