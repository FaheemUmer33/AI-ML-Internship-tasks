
---

## ✅ Task 4: General Health Query Chatbot (Prompt Engineering Based)

**File:** `README_Task4_GeneralHealth_Chatbot.md`

```markdown
# Task 4: General Health Query Chatbot (Prompt Engineering Based)

## Objective
Create a prompt-based chatbot that provides helpful and safe responses to general health questions.

---

## 🔧 Tools Used
- OpenAI GPT-3.5 API or Mistral-7B from Hugging Face

---

## 📜 Example Code (Python)
```python
from transformers import pipeline

generator = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.2")

prompt = "Act like a helpful medical assistant. What causes a sore throat?"

response = generator(prompt, max_new_tokens=100)
print(response[0]["generated_text"])



🔐 Safety Handling
Avoid giving explicit medical advice.

Add warnings like:

“This is not a substitute for professional medical advice.”

✅ Example Prompts
What causes a sore throat?

Is paracetamol safe for children?

How can I reduce a fever naturally?

✅ Skills Used
Prompt engineering

LLM usage via API

Safety filtering

