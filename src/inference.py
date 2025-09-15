import torch
import yaml
import json
from model import BigramLanguageModel

def generate_text():
    # 1. Load Configuration
    with open("./src/config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    device = 'cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu'

    # 2. Load Character Mappings
    with open(config['mappings_save_path'], 'r') as f:
        mappings = json.load(f)
    stoi = mappings['stoi']
    itos = mappings['itos']
    
    def encode(s): return [stoi[c] for c in s]
    def decode(l): return ''.join([itos[str(i)] for i in l]) # Ensure keys are strings if needed

    # 3. Initialize Model with correct vocab_size
    vocab_size = len(stoi)
    model = BigramLanguageModel(vocab_size)
    model.to(device)
    
    # 4. Load the trained model weights
    try:
        model.load_state_dict(torch.load(config['model_save_path'], map_location=device))
    except FileNotFoundError:
        print(f"Error: Model file not found at {config['model_save_path']}. Please train the model first.")
        return
        
    model.eval() # Set model to evaluation mode

    # 5. Generate Text
    print("✍️ Generating text...")
    # Start with a newline character as the prompt
    context = torch.zeros((1, 1), dtype=torch.long, device=device) 
    generated_tokens = model.generate(context, max_new_tokens=500)[0].tolist()
    
    print("\n--- GENERATED OUTPUT ---\n")
    print(decode(generated_tokens))
    print("\n------------------------\n")


if __name__ == '__main__':
    generate_text()