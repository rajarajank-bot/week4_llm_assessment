import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

np.random.seed(42)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

# 1. Single-Head Self-Attention
seq_len, d_model = 4, 8
X = np.random.randn(seq_len, d_model)
Q = X @ np.random.randn(d_model, d_model)
K = X @ np.random.randn(d_model, d_model)
V = X @ np.random.randn(d_model, d_model)

scores = (Q @ K.T) / np.sqrt(d_model)
attention_weights = softmax(scores)
single_head_output = attention_weights @ V

print("1. Single-Head Attention Weights (4x4):")
print(np.round(attention_weights, 4))
print("Row sums:", np.sum(attention_weights, axis=-1))

# 2. Multi-Head Attention (2 Heads)
num_heads, d_head = 2, d_model // 2
heads_out = []
for _ in range(num_heads):
    Qh = X @ np.random.randn(d_model, d_head)
    Kh = X @ np.random.randn(d_model, d_head)
    Vh = X @ np.random.randn(d_model, d_head)
    heads_out.append(softmax((Qh @ Kh.T) / np.sqrt(d_head)) @ Vh)

mha_output = np.concatenate(heads_out, axis=-1) @ np.random.randn(d_model, d_model)
print("\n2. Multi-Head Attention Output Shape:", mha_output.shape)

# 3. Sinusoidal Positional Encoding (10x8)
positions, dims = 10, 8
PE = np.zeros((positions, dims))
for pos in range(positions):
    for i in range(0, dims, 2):
        div_term = np.power(10000, (2 * (i // 2)) / dims)
        PE[pos, i] = np.sin(pos / div_term)
        if i + 1 < dims:
            PE[pos, i + 1] = np.cos(pos / div_term)

plt.figure(figsize=(7, 3.5))
plt.imshow(PE, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Encoding Value")
plt.title("Sinusoidal Positional Encoding (10x8)")
plt.xlabel("Dimension")
plt.ylabel("Position")
plt.tight_layout()
plt.savefig("positional_encoding.png")
print("\n3. Saved positional_encoding.png successfully.")

# 4. Hugging Face Fill-Mask (BERT) & Text Generation (GPT-2)
unmasker = pipeline("fill-mask", model="bert-base-uncased")
bert_res = unmasker("Transformers replaced recurrent [MASK] networks in NLP.", top_k=1)
print("\n4A. BERT Fill-Mask:", bert_res[0]["sequence"])

generator = pipeline("text-generation", model="gpt2")
gpt2_res = generator("Artificial intelligence in software development will", max_new_tokens=15, num_return_sequences=1)
print("4B. GPT-2 Generation:", gpt2_res[0]["generated_text"].strip())