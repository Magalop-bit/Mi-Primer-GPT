import torch
import torch.nn as nn
from torch.nn import functional as F

_PATH = 'data'

_BATCH_SIZE = 32 # how many independent sequences will we process in parallel?
_BLOCK_SIZE = 8 # what is the maximum context length for predictions?

max_iters = 5000
eval_interval = 300
eval_iters = 200
lr = 1e-2

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(1337)


# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx) # (B,T,C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions
            logits, loss = self(idx)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

class DataBuilder:

    def __init__(self):
        self.encode, self.decode, self.vocab_size = self.build_vocab()
        self.text = self.load_text()
        self.train_data, self.val_data = self.split_data(self.text, self.encode)

    def load_text(self):
        # wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
        with open(f'{_PATH}/input.txt', 'r', encoding='utf-8') as f:
            text = f.read()

        return text

    def build_vocab(self):
        # here are all the unique characters that occur in this text
        self.text = self.load_text()
        chars = sorted(list(set(self.text)))
        vocab_size = len(chars)
        # create a mapping from characters to integers
        stoi = { ch:i for i,ch in enumerate(chars) }
        itos = { i:ch for i,ch in enumerate(chars) }
        encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
        decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

        return encode, decode, vocab_size

    def split_data(self, text, encode):
        # Train and test splits
        data = torch.tensor(encode(text), dtype=torch.long)
        n = int(0.9*len(data)) # first 90% will be train, rest val
        train_data = data[:n]
        val_data = data[n:]

        return train_data, val_data

    # data loading
    def get_batch(self, split):
        # generate a small batch of data of inputs x and targets y
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - _BLOCK_SIZE, (_BATCH_SIZE,))
        x = torch.stack([data[i:i+_BLOCK_SIZE] for i in ix])
        y = torch.stack([data[i+1:i+_BLOCK_SIZE+1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y

@torch.no_grad()
def estimate_loss(model: BigramLanguageModel, databuilder: DataBuilder):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = databuilder.get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

if __name__ == '__main__':
    
    databuilder = DataBuilder()

    model = BigramLanguageModel(databuilder.vocab_size)
    m = model.to(device)

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for iter in range(max_iters):

        # every once in a while evaluate the loss on train and val sets
        if iter % eval_interval == 0:
            losses = estimate_loss(model, databuilder)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # sample a batch of data
        xb, yb = databuilder.get_batch('train')

        # evaluate the loss
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # generate from the model
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(databuilder.decode(m.generate(context, max_new_tokens=500)[0].tolist()))