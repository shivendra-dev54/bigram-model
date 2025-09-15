import torch
import yaml
from model import BigramLanguageModel
from data_utils import TextData

def train():
    # Load Configuration
    with open("./src/config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    device = 'cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu'
    config['device'] = device
    print(f"Using device: {device}")

    # Load, encode, and split
    data_manager = TextData(config)
    
    # Update config with the actual vocab size and save mappings
    config['vocab_size'] = data_manager.vocab_size
    data_manager.save_mappings()
    print(f"Vocabulary size: {config['vocab_size']}")

    # Initialize Model
    model = BigramLanguageModel(config['vocab_size'])
    model.to(device)

    # load model if available
    try:
        model.load_state_dict(torch.load(config['model_save_path'], map_location=device))
    except Exception as e:
        print("unable to load model")

    # Define Loss Estimation Function
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(config['eval_iters'])
            for k in range(config['eval_iters']):
                X, Y = data_manager.get_batch(split)
                logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    # Create Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['learning_rate']))

    # Training Loop
    print("Starting training...")
    for iter in range(config['max_iters']):
        if iter % config['eval_interval'] == 0 or iter == config['max_iters'] - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = data_manager.get_batch('train')

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save the final model
    torch.save(model.state_dict(), config['model_save_path'])
    print(f"✅ Model saved to {config['model_save_path']}")

if __name__ == '__main__':
    train()