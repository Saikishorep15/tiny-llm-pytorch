import torch
import torch.nn as nn

# Training text
text = """
AI is the future
AI will change the world
AI helps humans
Machine learning is powerful
Deep learning uses neural networks
"""

# Tokenization
words = text.split()
vocab = sorted(set(words))

word_to_ix = {word: i for i, word in enumerate(vocab)}
ix_to_word = {i: word for word, i in word_to_ix.items()}

# Prepare training pairs
data = []
for i in range(len(words) - 1):
    data.append((words[i], words[i+1]))

# Tiny language model
class TinyLLM(nn.Module):
    def __init__(self, vocab_size):
        super(TinyLLM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, 10)
        self.linear = nn.Linear(10, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.linear(x)
        return x

model = TinyLLM(len(vocab))

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training loop
for epoch in range(200):
    total_loss = 0

    for word, next_word in data:
        x = torch.tensor([word_to_ix[word]])
        y = torch.tensor([word_to_ix[next_word]])

        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if epoch % 20 == 0:
        print("Epoch:", epoch, "Loss:", total_loss)

# Prediction function
def predict(word):
    x = torch.tensor([word_to_ix[word]])
    pred = model(x)
    index = torch.argmax(pred).item()
    return ix_to_word[index]

print("AI ->", predict("AI"))
print("learning ->", predict("learning"))