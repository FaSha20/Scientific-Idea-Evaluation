# Updated test_key.py
import openai
import os

client = openai.OpenAI(
    api_key="58f2084d-959c-4612-91d8-5c9315f15e69",
    base_url="https://api.metisai.ir/openai/v1"
)

try:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello there"}],
        max_completion_tokens=20
    )
    print("Success:", response.choices[0].message.content.strip())
except Exception as e:
    print("Error:", str(e))