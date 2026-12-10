# =========================
# STEP 1: INSTALL & IMPORT
# =========================
!pip install cohere --quiet
import cohere
import pandas as pd

# =========================
# STEP 2: CONFIGURATION
# =========================
API_KEY = "eMeCSbs0LLwwl5aMx2YCvekHh8zbLRp8TEN85y3I"  # ✅ Your Cohere API key
RIDDLES_PATH = "/content/drive/MyDrive/haunted escape room/llm/riddles/Riddles.csv"  # ✅ Path to your riddles file

# Initialize Cohere client
co = cohere.Client(API_KEY)

# =========================
# STEP 3: LOAD RIDDLES
# =========================
df = pd.read_csv(RIDDLES_PATH)
assert "Riddle" in df.columns and "Answer" in df.columns, "CSV must have 'Riddle' and 'Answer' columns"

# =========================
# STEP 4: PROMPT BUILDER
# =========================
def build_fewshot_prompt(user_riddle, examples=3):
    sample = df.sample(n=examples)
    prompt = "You are a helpful assistant that solves riddles. Give the correct answer.\n\n"
    for _, row in sample.iterrows():
        prompt += f"Riddle: {row['Riddle']}\nAnswer: {row['Answer']}\n\n"
    prompt += f"Riddle: {user_riddle}\nAnswer:"
    return prompt

# =========================
# STEP 5: GET LLM RESPONSE
# =========================
def get_riddle_answer(user_riddle):
    prompt = build_fewshot_prompt(user_riddle)
    response = co.generate(
        model='command',
        prompt=prompt,
        max_tokens=30,
        temperature=0.3,
        stop_sequences=["\n"]
    )
    return response.generations[0].text.strip()

# =========================
# STEP 6: USER INPUT
# =========================
# Ask the user to enter a riddle
user_question = input("🧩 Ask your riddle: ")

# Get the LLM's answer
answer = get_riddle_answer(user_question)

# Show result
print("\n💬 You asked:", user_question)
print("✅ LLM's Answer:", answer)
