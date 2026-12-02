from dotenv import load_dotenv
from google import genai

load_dotenv()

client=genai.Client()
prompt=f"""
What is langchain? Please provide a detailed explanation of its features, use cases, and benefits in the context of natural language processing and machine learning. Additionally, include examples of how langchain can be implemented in real-world applications.
"""

response=client.models.generate_content(
    model="gemini-3.6-flash",
    contents=prompt,
)

print(response.text)