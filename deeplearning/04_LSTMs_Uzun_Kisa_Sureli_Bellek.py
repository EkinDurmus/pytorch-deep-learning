"""
LSTM: RNN'lerin bellek sorunlarını çözmek için geliştirilmiş bir tür RNN'dir.
Forget Gate: Önceki hücre bilgisinden ne kadarının korunacağına ve ne kadarının korunmayacağına karar verir
Input Gate: Yeni bilginin hücre durumuna eklenip eklenmeyeceğine karar verir.
Output Gate: Hücre durumundan ne kadar bilginin çıkacağına karar verir.

Problem Tanımı: LSTM ile metin türetme
"""

# %% libraries
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter #kelime frekanslarını hesaplamak için
from itertools import product #grid search için kombinasyon oluşturmak

# %% veri yükleme ve ön işleme(preprocessing)
#ürün yorumları
text = """Bu ürün beklentimi fazlasıyla karşıladı. 
Malzeme kalitesi gerçekten çok iyi. 
Kargo hızlı ve sorunsuz bir şekilde elime ulaştı. 
Fiyatına göre performansı harika.
Kesinlikle tavsiye ederim ve öneririm!"""

#veri ön işleme
#1)noktalama işaretlerinden kurtul
#2)küçük harf dönüşümü 
#3)kelimeleri böl

words = text.replace(".","").replace("!","").lower().split()

#kelime frekasnlarını hesapla ve indeksleme oluştur
word_counts = Counter(words)
vocab = sorted(word_counts, key=word_counts.get, reverse=True) #kelime frekansına göre küçükten büyüğe sırala
word_to_ix = {word: i for i, word in enumerate(vocab)}
ix_to_word = {i: word for i, word in enumerate(vocab)}

#eğitim verisi hazırlama
data = [(words[i], words[i+1]) for i in range(len(words)-1)] #burda -1 vermeseydik öneririmden sonraki kelimeyi de arardı ve index hatası çıkardı.

# %%lstm modeli tanımlama
class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(LSTM, self).__init__() #bir üst sınıfın constructor ını çağırma
        self.embedding = nn.Embedding(vocab_size, embedding_dim) #embedding katmanı
        self.lstm = nn.LSTM(embedding_dim, hidden_dim) #LSTM katmanı
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x): #ileri besleme fonksiyonu
        """
        input -> embedding -> lstm -> fc -> output
        """
        x= self.embedding(x) #input->embedding
        lstm_out, _ = self.lstm(x.view(1,1,-1))
        output = self.fc(lstm_out.view(1,-1))
        return output

model = LSTM(len(vocab), embedding_dim=8, hidden_dim=32)

# %% hyperparameter tuning

#kelime listesi -> tensor
def prepare_squence(seq, to_ix):
    return torch.tensor([to_ix[w] for w in seq], dtype=torch.long)

#hyperparameter tuning kombinasyonlarını belirle
embedding_sizes = [8,16] #denenecek embedding boyutları
hidden_sizes = [32,64] #denenecek gizli katman boyutları
learning_rates = [0.01, 0.005] #öğrenme oranı

best_loss = float("inf") #en düşük kayıp değerini saklamak için bir değişken
best_params = {} #en iyi parametreleri saklamak için boş bir dictionary

print("Hyperparameter tuning başlıyor...")

#grid search
for emb_size, hidden_size, lr in product(embedding_sizes, hidden_sizes, learning_rates):
    print(f"Deneme: Embedding: {emb_size}, Hidden: {hidden_size}, Learning Rate: {lr}")

    #modeli tanımla
    model = LSTM(len(vocab), emb_size, hidden_size) #seçilen parametreler ile model oluştur
    loss_function = nn.CrossEntropyLoss() #entropi kayıp fonk
    optimizer = optim.Adam(model.parameters(), lr=lr) #seçilen lr ile adam optimizeri

    epochs = 50
    total_loss = 0
    for epoch in range(epochs):
        epoch_loss = 0 # epoch başlangıcında kaybı sıfırlayalım
        for word, next_word in data:
            model.zero_grad() #gradyanları sıfırla
            input_tensor = prepare_squence([word], word_to_ix) #girdiyi tensore çevir
            target_tensor = prepare_squence([next_word], word_to_ix) #hedef kelimeyi tensore dönüştür
            output = model(input_tensor) #prediction
            loss = loss_function(output, target_tensor)
            loss.backward() #geri yayılım işlemi uygula
            optimizer.step() #parametreleri güncelle
            epoch_loss += loss.item()

        if epoch %10 == 0:
            print(f"Epoch: {epoch}, Loss: {epoch_loss:.5f}")
        total_loss = epoch_loss

    if total_loss < best_loss:
        best_loss = total_loss
        best_params = {"embedding_dim": emb_size, "hidden_dim":hidden_size, "learning_rate":lr}

    print()

print(f"Best params: {best_params}")

# %% lstm training

final_model = LSTM(len(vocab), best_params['embedding_dim'], best_params['hidden_dim'])
optimizer = optim.Adam(final_model.parameters(), lr = best_params['learning_rate'])
loss_function = nn.CrossEntropyLoss()

print("Final model training")
epochs = 100
for epoch in range(epochs):
    epoch_loss = 0
    for word, next_word in data:
        final_model.zero_grad()
        input_tensor = prepare_squence([word], word_to_ix)
        target_tensor = prepare_squence([next_word], word_to_ix)
        output = final_model(input_tensor)
        loss = loss_function(output, target_tensor)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 10 == 0:
        print(f"Final Model Epoch: {epoch}, Loss: {epoch_loss:.5f}")

# %% test ve değerlendirme

#kelime tahmini fonksiyonu. başlangıç kelimesi ve n adet kelime üretmesini sağla
def predict_sequence(start_word, num_words):
    current_word = start_word #şu anki kelime başlangıç kelimesi olarak ayarlanır
    output_sequence = [current_word] #çıktı dizisi

    for _ in range(num_words): #belirtilen sayıda kelime tahmini
        with torch.no_grad(): #gradyan hesaplaması yapmadan
            input_tensor = prepare_squence([current_word], word_to_ix) #kelime -> tensor
            output = final_model(input_tensor)
            predict_idx = torch.argmax(output).item() #en yüksek olasılığa sahip kelimenin indexi
            predicted_word = ix_to_word[predict_idx] #indexe karşılık gelen kelimeyi return eder
            output_sequence.append(predicted_word)
            current_word = predicted_word #bir sonraki tahmin için mevcut kelimeleri güncelle
        return output_sequence #tahmin edilen kelime dizisi return edilir

start_word = "ürün"
num_predictions = 1
predicted_sequence = predict_sequence(start_word, num_predictions)
print("".join(predicted_sequence))