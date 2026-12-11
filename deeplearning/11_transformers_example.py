"""
sınıflandırma projesi gerçekleştir
pozitif ve negatif commentlerden oluşan bir veri seti
"""

# %% libraries
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split #veri setini train ve test olarak 2ye böler
from sklearn.metrics import accuracy_score
import string
from collections import Counter

# %% verinin tanımlanması ve veri ön işleme

positive_sentences = [
    "this is amazing",
    "I really love this",
    "great job on this project",
    "this exceeded my expectations",
    "such a wonderful experience",
    "everything works smoothly",
    "I am very happy with this",
    "fantastic results so far",
    "this is super helpful",
    "best decision I have made",
    "clean design and fast performance",
    "I would definitely recommend this",
    "so glad I tried this",
    "this made my day much better",
    "impressive quality and attention to detail",
    "easy to use and intuitive",
    "I enjoy using this every day",
    "brilliant idea and execution",
    "totally worth it",
    "five stars from me",
    "the new update is awesome",
    "smooth and reliable experience",
    "I feel much more productive now",
    "this solved my problem right away",
    "really nice touch",
    "clear instructions and great support",
    "I like how simple this is",
    "outstanding work by the team",
    "a pleasure to work with",
    "this is top notch",
    "very pleasant surprise",
    "I am impressed by the speed",
    "accurate and easy to follow",
    "couldn't be happier with the outcome",
    "such a cool feature",
    "everything looks great",
    "strong performance under load",
    "helpful and friendly response",
    "I appreciate the effort put into this",
    "this is a huge improvement",
    "neat, organized, and effective",
    "works like a charm",
    "I love the new interface",
    "consistent and dependable",
    "great value for the money",
    "this is so convenient",
    "a breath of fresh air",
    "spot on with every detail",
    "I had a great time with this",
    "super clean and well structured",
    "this is remarkably good",
    "very satisfied with the service",
    "makes complex tasks feel easy",
    "another great release",
    "I am excited to use this more",
    "high quality and durable",
    "friendly, fast, and accurate",
    "this is exactly what I needed",
    "charming and well thought out",
    "smooth sailing from start to finish",
    "I genuinely like this a lot",
    "great balance of features",
    "so refreshing and clear",
    "reliable even on older devices",
    "this is a solid choice",
    "love how responsive it is",
    "well done on every front",
    "it saved me so much time",
    "pleasant and stress free",
    "this feels polished and complete",
    "great community and resources",
    "I am thrilled with this result",
    "very smart approach",
    "easy to pick up quickly",
    "this is truly inspiring",
    "clean code and clear output",
    "a joy to use",
    "everything arrived on time and intact",
    "this is remarkably smooth",
    "great attention to usability",
    "I like the direction this is taking",
    "helpful without being pushy",
    "terrific job overall",
    "this is a game changer for me",
    "sturdy, practical, and stylish",
    "I feel confident using this",
    "nice and straightforward",
    "a very positive experience",
    "this hits the mark",
    "I love how flexible this is",
    "clear, concise, and useful",
    "great teamwork and communication",
    "this is delightful",
    "fast loading and zero lag",
    "I recommend it to everyone",
    "such a smart design choice",
    "everything fits together nicely",
    "a standout experience",
    "I am really pleased with this",
    "simply wonderful",
]

negative_sentences = [
    "I do not like this",
    "this is terrible",
    "very disappointed with the result",
    "it barely works at all",
    "a complete waste of time",
    "this is frustrating and slow",
    "I regret trying this",
    "poor quality and sloppy work",
    "nothing seems to work properly",
    "this is way too complicated",
    "I would not recommend this",
    "horrible experience from start to finish",
    "this made things worse",
    "so annoying to deal with",
    "completely missed the point",
    "it crashes way too often",
    "I am unhappy with this purchase",
    "confusing and poorly explained",
    "total letdown",
    "one star at best",
    "the latest change broke everything",
    "laggy, buggy, and unreliable",
    "this feels rushed and unfinished",
    "did not solve my issue at all",
    "really bad design choice",
    "unhelpful support and slow replies",
    "I dislike how clunky this is",
    "subpar work all around",
    "painful to use",
    "this is far below standard",
    "unpleasant surprise",
    "way too slow for daily use",
    "inaccurate and misleading",
    "far from what I expected",
    "such a pointless feature",
    "everything looks messy",
    "falls apart under basic use",
    "rude and dismissive response",
    "barely any effort went into this",
    "this is a step backward",
    "cluttered, chaotic, and ineffective",
    "keeps failing for no clear reason",
    "I hate the new layout",
    "inconsistent and unpredictable",
    "not worth the money at all",
    "this is deeply inconvenient",
    "exhausting and draining",
    "missed every important detail",
    "I had a miserable time with this",
    "messy and poorly organized",
    "this is remarkably bad",
    "very dissatisfied with the service",
    "turns simple tasks into a headache",
    "another disappointing release",
    "I have no desire to use this again",
    "cheap and flimsy",
    "slow, confusing, and error prone",
    "this is not what I asked for",
    "careless and poorly thought out",
    "trouble at every single step",
    "I genuinely dislike this",
    "badly balanced and awkward",
    "so dull and repetitive",
    "unreliable even on good hardware",
    "this is a poor choice",
    "frustratingly unresponsive",
    "let down on every front",
    "it wasted hours of my time",
    "stressful and irritating",
    "this feels half baked",
    "lack of proper documentation",
    "I am annoyed by how this behaves",
    "not a smart approach at all",
    "way too hard to figure out",
    "this is truly discouraging",
    "spaghetti logic and unclear output",
    "a chore to get through",
    "arrived late and damaged",
    "this is painfully slow",
    "ignores basic usability",
    "I dislike where this is heading",
    "useless and distracting",
    "terrible job overall",
    "this ruined my workflow",
    "fragile, awkward, and impractical",
    "I do not trust this output",
    "convoluted and unnecessarily hard",
    "a very negative experience",
    "this misses the mark completely",
    "too rigid and limiting",
    "vague, wordy, and unhelpful",
    "poor communication throughout",
    "this is dreadful",
    "constant freezing and delays",
    "I tell people to avoid it",
    "such a bad design decision",
    "nothing lines up properly",
    "a disappointing experience",
    "I am really unhappy with this",
    "simply awful",
]

#veri ön işleme
def preprocess(text):
    text = text.lower() 
    text = text.translate(str.maketrans("","", string.punctuation))
    return text

# veri seti oluşturma
data = positive_sentences + negative_sentences
labels = [1] * len(positive_sentences) + [0] * len(negative_sentences)

#veriyi ön işle
data = [preprocess(sentence) for sentence in data]

#vocab (kelime dağarcığı) oluştur
all_words = "".join(data).split()
word_counts = Counter(all_words)
vocab = {word: idx+1 for idx, (word,_)in enumerate(word_counts.items())}
vocab["<PAD>"]=0 #padding özel token tanımla

max_len = 15
def sentence_to_tensor(sentence, vocab, max_len = 15):
    tokens = sentence.split() #cümleyi tokenlara yani kelimelere ayır
    indices = [vocab.get(word,0) for word in tokens] #indeksleri alma
    indeces = indices[:max_len]
    indices += [0]*(max_len - len(indices))
    return torch.tensor(indices)

X = torch.stack([sentence_to_tensor(sentence, vocab, max_len) for sentence in data])
y = torch.tensor(labels)

#training test split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

# %% transformer modelinin oluşturulması

class TransformerClass (nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes):
        super(TransformerClass, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, max_len, embedding_dim))
        self.transformer = nn.Transformer(d_model=embedding_dim, #embedding vektör boyutu
                                          nhead=num_heads, #multi head attention mekanizmasındaki başlık sayısı
                                          num_encoder_layers = num_layers, #transformer encode katmanı sayısı
                                          dim_feedforward=hidden_dim) #encoder içinde bulunan gizli katman boyutu
        self.fc = nn.Linear(embedding_dim*max_len, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embedded = self.embedding(x) + self.positional_encoding
        output = self.transformer(embedded, embedded)
        output =output.view(output.size(0), -1)
        output = torch.relu(self.fc(output))
        output = self.out(output)
        output = self.sigmoid(output)
        return output

model =TransformerClass(len(vocab), 32,4,4,64,1)

# %% training

vocab_size = len(vocab)
embedding_dim = 32
num_heads = 4
num_layers = 4
hidden_dim = 64
num_classes = 1 #olumlu ve olumsuz yorumlar

model = TransformerClass(vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes)

#loss fonksiyonu ve optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

#training
number_epochs = 30
model.train() #modeli training moduna al
for epoch in range(number_epochs):
    optimizer.zero_grad() #gradyanları sıfırla
    output = model(X_train.long()).squeeze()
    loss = criterion(output, y_train.float())
    loss.backward() #gradyanları hesapla
    optimizer.step()

print(f"Epoch {epoch+1}/{number_epochs} loss:{loss}")


# %% test

model.eval()
with torch.no_grad():
    y_pred = model(X_test.long()).squeeze()
    y_pred = (y_pred > 0.5).float()

    y_pred_training = model(X_train.long()).squeeze()
    y_pred_training = (y_pred_training > 0.5).float()

accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy}")
accuracy_train = accuracy_score(y_train, y_pred_training)
print(f"Train accuracy: {accuracy_train}")