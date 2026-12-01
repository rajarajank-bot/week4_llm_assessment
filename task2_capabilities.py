import os, time, json
from typing import List
from pydantic import BaseModel, ValidationError
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.8-flash")

class ResumeProfile(BaseModel):
    name: str
    skills: List[str]
    years_experience: float

def call_api(sys_msg, user_msg, temp=0.0, top_p=0.95, json_schema=None):
    cfg = {"system_instruction": sys_msg, "temperature": temp, "top_p": top_p}
    if json_schema:
        cfg["response_mime_type"] = "application/json"
        cfg["response_schema"] = json_schema
    for a in range(4):
        try:
            r = client.models.generate_content(model=MODEL_NAME, contents=user_msg, config=types.GenerateContentConfig(**cfg))
            return r.text.strip()
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                time.sleep(2 * (a + 1))
            else:
                return f"Error: {e}"
    return "Error: Server busy"

# 1. Golden Set (15 Tickets evaluated in 1 batch call per prompt version = 3 calls total)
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

print("--- 1. Ticket Classification Accuracy ---", flush=True)
numbered_tickets = "\n".join([f"{i+1}. {t[0]}" for i, t in enumerate(tickets)])
for v in ["v1_basic.txt", "v2_structured.txt", "v3_fewshot.txt"]:
    sp = open(f"prompts/{v}").read().strip()
    batch_prompt = f"{sp}\nClassify all 15 tickets below, one per line as 'Number. Category | Priority':\n{numbered_tickets}"
    res_lines = call_api("Follow instructions strictly.", batch_prompt, 0).splitlines()
    ok = sum(1 for (_, exp), line in zip(tickets, res_lines) if exp.lower() in line.lower())
    print(f"{v}: {ok}/15 ({(ok/15)*100:.1f}%)", flush=True)

# 2. Chain of Thought (2 batch calls total)
problems = [
    "1. If 3 shirts take 3 hours to dry in the sun, how long do 12 shirts take?",
    "2. Store has 45 apples, sells 18, gets 30 more, sells 22. How many left?",
    "3. John is twice as old as Mary. In 5 years, sum of ages is 40. How old is Mary now?",
    "4. A 150m train passes a pole in 15s. Speed in km/hr?",
    "5. If you overtake the person in 2nd place in a race, what place are you in?"
]
prob_block = "\n".join(problems)

print("\n--- 2. Chain of Thought ---", flush=True)
d_lines = call_api("Give only final short answer per line (1 to 5).", prob_block, 0).splitlines()
c_lines = call_api("Solve each 1-5 step by step, ending each line with Final: <answer>.", prob_block, 0).splitlines()
for d, c in zip(d_lines[:5], c_lines[:5]):
    print(f"Direct: {d} | CoT: {c}", flush=True)

# 3. Temperature & Top-P (4 calls total)
print("\n--- 3. Temperature & Top-P ---", flush=True)
cp = "Give 5 unique brand names and 5-word taglines for a coffee shop on Mars, one per line."
for t, tp in [(0.0, 0.95), (0.7, 0.95), (1.2, 0.95), (1.2, 0.3)]:
    outs = [line.strip() for line in call_api("Be creative.", cp, t, tp).splitlines() if line.strip()][:5]
    print(f"Temp={t}, Top-P={tp} -> Generated: {len(outs)} | Sample: {outs[0] if outs else ''}", flush=True)

# 4. Pydantic Validation (10 fast calls)
resumes = [
    "Arjun Kumar is a backend developer with 4.5 years of experience in Python, Django, and PostgreSQL.",
    "Priya Nair brings 7 years of expertise in React, TypeScript, and AWS cloud architecture.",
    "Karthik Raj, a fresher with 0 years experience, skilled in C++, Java, and HTML.",
    "Deepa Menon has worked for 3 years as a Data Analyst using SQL, Excel, and PowerBI.",
    "Vikram Sethi is a DevOps lead with 8.5 years of experience in Docker, Kubernetes, and Terraform."
]

print("\n--- 4. Pydantic Validation ---", flush=True)
pi, ji = 0, 0
for r in resumes:
    try: ResumeProfile.model_validate_json(call_api("Extract fields.", f"Extract name, skills, years_experience from: {r}", 0))
    except ValidationError: pi += 1
    try: ResumeProfile.model_validate_json(call_api("Extract resume data.", r, 0, json_schema=ResumeProfile))
    except ValidationError: ji += 1
print(f"Plain: {pi}/5 invalid JSON | JSON mode: {ji}/5 invalid", flush=True)