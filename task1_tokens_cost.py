import tiktoken
import json

enc = tiktoken.get_encoding("cl100k_base")

sample_sentence = "Large Language Models are transforming modern software engineering."
sample_paragraph = (
    "Transformer architectures rely on self-attention mechanisms to process input sequences "
    "in parallel. Unlike recurrent neural networks, they capture long-range dependencies "
    "efficiently, making them ideal for scaling to billions of parameters."
)
sample_page = " ".join(["Enterprise AI requires strict evaluation and cost monitoring."] * 60)
sample_json = json.dumps({"ticket_id": 1042, "category": "Billing", "priority": "High", "status": "Open"})
sample_multilingual = "L'intelligence artificielle transforme profondement le genie logiciel moderne."

texts = {
    "Sentence": sample_sentence,
    "Paragraph": sample_paragraph,
    "Page (~480 words)": sample_page,
    "JSON": sample_json,
    "French Sentence": sample_multilingual
}

print(f"{'Text Type':<20} | {'Words':<8} | {'Tokens':<8} | {'Words/Token':<12} | {'Fits 8k?':<10} | {'Fits 128k?'}")
print("-" * 80)

for name, text in texts.items():
    tokens = enc.encode(text)
    num_tokens = len(tokens)
    num_words = len(text.split())
    wpt = round(num_words / num_tokens, 2) if num_tokens > 0 else 0
    fits_8k = "Yes" if num_tokens <= 8192 else "No"
    fits_128k = "Yes" if num_tokens <= 131072 else "No"
    print(f"{name:<20} | {num_words:<8} | {num_tokens:<8} | {wpt:<12} | {fits_8k:<10} | {fits_128k}")

def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    return ((input_tokens / 1_000_000) * price_in) + ((output_tokens / 1_000_000) * price_out)

chats_per_month = 1000 * 30
total_in = chats_per_month * 1500
total_out = chats_per_month * 400
monthly_cost = estimate_cost(total_in, total_out, price_in=0.15, price_out=0.60)

print(f"\nMonthly Input Tokens: {total_in:,}")
print(f"Monthly Output Tokens: {total_out:,}")
print(f"Estimated Monthly Cost: ${monthly_cost:.2f}")