import importlib.util
import torch

# load your GPT class from stages/06_gpt.py (the same way generate.py does)
spec = importlib.util.spec_from_file_location('gpt', 'stages/06_gpt.py')
gpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt)

model = gpt.GPT().to(gpt.device)
model.eval()

B = gpt.block_size
print("block_size (context window):", B)

# 1. exactly B tokens: fits the window
idx = torch.zeros((1, B), dtype=torch.long, device=gpt.device)
with torch.no_grad():
    logits, _ = model(idx)
print(f"T = {B}   → works, logits shape {tuple(logits.shape)}")

# 2. one token MORE than the window, on the CPU (where lookups are checked)
model_cpu = gpt.GPT().to("cpu")
model_cpu.eval()
idx_long = torch.zeros((1, B + 1), dtype=torch.long)          # CPU tensor
try:
    with torch.no_grad():
        model_cpu(idx_long)                                     # CPU model
except Exception as e:
    print(f"T = {B + 1}   → {type(e).__name__}: {e}")
# 3. the fix your generate() uses: keep only the last B tokens
cropped = idx_long[:, -B:].to(gpt.device)
with torch.no_grad():
    logits, _ = model(cropped)
print(f"after crop T = {cropped.shape[1]} → works again, logits shape {tuple(logits.shape)}")


print("\n--- KV cache vs attention, as the window grows ---")
n_layer, n_head, n_embd = gpt.n_layer, gpt.n_head, gpt.n_embd
bytes_per = 4                                    # float32

weights_mb = sum(p.numel() for p in model.parameters()) * bytes_per / 1e6
print(f"model weights: {weights_mb:.1f} MB")

print(f"{'T':>6} | {'KV cache (MB)':>13} | {'attention scores per layer':>27}")
for T in [256, 512, 1024, 2048]:
    kv_mb = 2 * n_layer * T * n_embd * bytes_per / 1e6     # K and V, every layer, every token
    scores = n_head * T * T                                  # T × T grid for each head
    print(f"{T:>6} | {kv_mb:>13.1f} | {scores:>27,}")