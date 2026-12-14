import importlib.util
import sys
import torch

# usage: python stages/generate.py [number_of_characters]
# Loads the weights saved by 06_gpt.py (same PRESET) and prints new text, no retraining.
spec = importlib.util.spec_from_file_location('gpt', 'stages/06_gpt.py')
gpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt)

n_chars = int(sys.argv[1]) if len(sys.argv) > 1 else 500
model = gpt.GPT().to(gpt.device)
model.load_state_dict(torch.load(f'gpt_{gpt.PRESET}.pt', map_location=gpt.device))
model.eval()
start = torch.zeros((1, 1), dtype=torch.long, device=gpt.device)
print(gpt.decode(model.generate(start, n_chars, temp=1.0)[0].tolist()))
