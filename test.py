import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def test_api():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("❌ API key not found")
        return

    print("Loaded key prefix:", api_key[:12])

    try:
        client = OpenAI(api_key=api_key)

        response = client.chat.completions.create(
            model="gpt-4o-mini",   # fast + cheap model
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            max_tokens=50
        )

        print("✅ Success")
        print(response.choices[0].message.content)

    except Exception as e:
        print("❌ Error:", e)

if __name__ == "__main__":
    test_api()