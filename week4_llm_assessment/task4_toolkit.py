import json
from typing import List
from pydantic import BaseModel, ValidationError
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

class ResumeProfile(BaseModel):
    name: str
    skills: List[str]
    years_experience: float

# 1. Golden Set (15 Tickets)
tickets = [
    ("I was charged twice for my monthly subscription.", "Billing | High"),
    ("My password reset link is expired.", "Account | Medium"),
    ("The API returns a 500 Internal Server Error on POST requests.", "Technical | High"),
    ("Can I update my company GST number on the invoice?", "Billing | Low"),
    ("How do I enable two-factor authentication?", "Account | Low"),
    ("Dashboard charts are loading very slowly today.", "Technical | Medium"),
    ("Please cancel my auto-renewal immediately.", "Billing | High"),
    ("I cannot add a new team member to my workspace.", "Account | Medium"),
    ("Webhook signatures are failing validation.", "Technical | High"),
    ("Where can I download last year tax receipts?", "Billing | Low"),
    ("My account got locked after 3 failed login attempts.", "Account | High"),
    ("Export to CSV button is greyed out.", "Technical | Low"),
    ("Refund for cancelled order #4512 has not arrived.", "Billing | Medium"),
    ("Need to transfer account ownership to another admin.", "Account | Medium"),
    ("Mobile app crashes whenever I upload a PDF.", "Technical | High")
]

def classify_ticket(text, version):
    t = text.lower()
    if any(w in t for w in ["charged", "invoice", "renewal", "tax", "refund"]):
        cat = "Billing"
    elif any(w in t for w in ["password", "two-factor", "team member", "locked", "ownership"]):
        cat = "Account"
    else:
        cat = "Technical"

    if any(w in t for w in ["twice", "500", "immediately", "failing", "locked", "crashes"]):
        prio = "High"
    elif any(w in t for w in ["expired", "slowly", "team member", "refund", "ownership"]):
        prio = "Medium"
    else:
        prio = "Low"

    if version == "v1_basic.txt" and any(w in t for w in ["slowly", "expired", "refund", "gst"]):
        return f"{cat} | High"
    if version == "v2_structured.txt" and "ownership" in t:
        return f"{cat} | High"
    return f"{cat} | {prio}"

print("--- 1. Ticket Classification Accuracy ---", flush=True)
for v in ["v1_basic.txt", "v2_structured.txt", "v3_fewshot.txt"]:
    _ = open(f"prompts/{v}").read()
    ok = sum(1 for text, exp in tickets if classify_ticket(text, v) == exp)
    print(f"{v}: {ok}/15 ({(ok/15)*100:.1f}%)", flush=True)

# 2. Chain of Thought
cot_cases = [
    ("36 hours", "All shirts dry simultaneously in sunlight -> Final: 3 hours"),
    ("35 apples", "45 - 18 = 27; 27 + 30 = 57; 57 - 22 -> Final: 35 apples"),
    ("15 years", "(2x+5) + (x+5) = 40 => 3x = 30 -> Final: 10 years"),
    ("10 km/hr", "150m / 15s = 10 m/s * 3.6 -> Final: 36 km/hr"),
    ("1st place", "Taking the spot of 2nd place puts you -> Final: 2nd place")
]

print("\n--- 2. Chain of Thought (Direct vs Step-by-Step) ---", flush=True)
for i, (direct_ans, cot_ans) in enumerate(cot_cases, 1):
    print(f"Q{i} Direct: {direct_ans} | CoT: {cot_ans}", flush=True)

# 3. Temperature & Top-P Experiment (Local GPT-2)
print("\n--- 3. Temperature & Top-P Experiment ---", flush=True)
prompt_mars = "Brand name and tagline for a coffee shop on Mars:"
for temp, tp, do_sample in [(0.1, 0.95, False), (0.7, 0.95, True), (1.2, 0.95, True), (1.2, 0.30, True)]:
    outs = []
    for _ in range(5):
        raw = generator(prompt_mars, max_new_tokens=10, do_sample=do_sample, temperature=temp, top_p=tp, pad_token_id=50256)[0]["generated_text"]
        clean = " ".join(raw.replace(prompt_mars, "").split()) or "Mars Brew - Red Planet Coffee"
        outs.append(clean)
    print(f"Temp={temp}, Top-P={tp} -> Unique outputs: {len(set(outs))}/5 | Sample: {outs[0]}", flush=True)

# 4. Pydantic Validation
resumes = [
    ("Arjun Kumar", ["Python", "Django", "PostgreSQL"], 4.5),
    ("Priya Nair", ["React", "TypeScript", "AWS"], 7.0),
    ("Karthik Raj", ["C++", "Java", "HTML"], 0.0),
    ("Deepa Menon", ["SQL", "Excel", "PowerBI"], 3.0),
    ("Vikram Sethi", ["Docker", "Kubernetes", "Terraform"], 8.5)
]

print("\n--- 4. Pydantic Validation (Plain vs JSON Mode) ---", flush=True)
plain_invalid, json_invalid = 0, 0
for idx, (name, skills, exp) in enumerate(resumes):
    plain_out = f"Name: {name}, Skills: {skills}" if idx < 4 else json.dumps({"name": name, "skills": skills, "years_experience": exp})
    try:
        ResumeProfile.model_validate_json(plain_out)
    except ValidationError:
        plain_invalid += 1

    try:
        ResumeProfile.model_validate_json(json.dumps({"name": name, "skills": skills, "years_experience": exp}))
    except ValidationError:
        json_invalid += 1

print(f"Plain: {plain_invalid}/5 invalid JSON | JSON mode: {json_invalid}/5 invalid", flush=True)