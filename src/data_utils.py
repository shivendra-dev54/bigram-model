import torch
import json

class TextData:
    """
    Handles loading, processing, and batching of text data.
    """
    def __init__(self, config):
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() and self.config['device'] == 'cuda' else 'cpu'

        # Load and inspect data
        with open(config['data_path'], 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Create character mappings
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = { ch:i for i, ch in enumerate(chars) }
        self.itos = { i:ch for i, ch in enumerate(chars) }

        # Encode the entire dataset and store it as a tensor
        data = torch.tensor(self.encode(text), dtype=torch.long)
        
        # Split into training and validation sets
        n = int(0.9 * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def encode(self, text_string):
        return [self.stoi[c] for c in text_string]

    def decode(self, token_list):
        return ''.join([self.itos[i] for i in token_list])
    
    def save_mappings(self):
        """Saves the character mappings to the path specified in config."""
        mappings = {"stoi": self.stoi, "itos": self.itos}
        with open(self.config['mappings_save_path'], 'w') as f:
            json.dump(mappings, f)
        print(f"✅ Mappings saved to {self.config['mappings_save_path']}")

    def get_batch(self, split):
        """
        Generates a small batch of data with inputs x and targets y.
        """
        data = self.train_data if split == 'train' else self.val_data
        
        # Generate random starting points for each batch item
        ix = torch.randint(len(data) - self.config['block_size'], (self.config['batch_size'],))
        
        # Create input sequences (x)
        x = torch.stack([data[i : i + self.config['block_size']] for i in ix])
        
        # Create target sequences (y), which are shifted by one
        y = torch.stack([data[i + 1 : i + self.config['block_size'] + 1] for i in ix])
        
        x, y = x.to(self.device), y.to(self.device)
        return x, y