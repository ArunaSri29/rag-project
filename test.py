import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env
load_dotenv()

# Read Groq API Key
api_key = os.getenv("GROQ_API_KEY")
print(f"API Key loaded: {api_key[:10]}...")  # Only print first 10 characters

# Create client — key point: base_url points to Groq
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"  # Groq's OpenAI-compatible endpoint
)

# Send request
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",  # Groq's model name
    messages=[
        {"role": "user", "content": "Explain what RAG is in one sentence."}
    ]
)

# Print answer
print("\nLLM response:")
print(response.choices[0].message.content)

# Print token usage
print(f"\nToken usage: input {response.usage.prompt_tokens}, output {response.usage.completion_tokens}")