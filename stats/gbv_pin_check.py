import sys, torch, transformers
sys.path.insert(0, sys.argv[1])
from src.kvcache import KVCacheModel
from transformers import LlamaConfig, LlamaForCausalLM
torch.manual_seed(0)
m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)).eval()
k = KVCacheModel(m, 64, temperature=0.4)
x = torch.randint(0, 64, (1, 5))
try:
    out = k.generate(x, 3)
    print("OK, no crash; past type", type(k.past_key_values).__name__)
except Exception as e:
    print("CRASH:", type(e).__name__, str(e)[:200], "| past type", type(k.past_key_values).__name__)
print(sys.version.split()[0], torch.__version__, transformers.__version__)
