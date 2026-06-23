import numpy as np
import torch

path = 'data'
input_file_path = f'{path}/input.txt'

class BuildInt:
    def __init__(self, proportion=0.9):
        self.proportion = proportion

    def make_bins(self):
        with open(f'{path}/input.txt', 'r', encoding='utf-8') as f:
            text = f.read()

        # here are all the unique characters that occur in this text
        chars = sorted(list(set(text)))
        vocab_size = len(chars)
        # create a mapping from characters to integers
        stoi = { ch:i for i,ch in enumerate(chars) }
        itos = { i:ch for i,ch in enumerate(chars) }
        encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
        decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

        # Train and test splits
        data = torch.tensor(encode(text), dtype=torch.long)
        n = len(data)
        
        train_data = data[:int(n*self.proportion)]
        val_data = data[int(n*self.proportion):]

        torch.save(train_data, f'{path}/Int_train.pk')
        torch.save(val_data, f'{path}/Int_val.pk')

if __name__ == '__main__':
    buildint = BuildInt()
    buildint.make_bins()