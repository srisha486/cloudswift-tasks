from pathlib import Path
from dotenv import load_dotenv
from google import genai

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


client = genai.Client()

PROMPT_TEMPLATE = """You are a helpful Support Ticket Classifier.
For every customer message, pick:
- Category: Billing, Technical, Access/Account, or General
- Priority: Low, Medium, or High

First, think briefly in 1-2 short sentences about what the customer is saying and how urgent it is (if there are two issues, focus on the biggest problem first).
Then write the Category and Priority.

Use this exact format:
Reasoning: <your short 1-2 sentence thought>
Category: <Billing | Technical | Access/Account | General>
Priority: <Low | Medium | High>

Example 1:
Message: "I was charged twice on my card this month."
Reasoning: The customer mentions a double charge on their card, which is a billing problem with medium urgency.
Category: Billing
Priority: Medium

Example 2:
Message: "The app crashes every time I click export and our team cannot work."
Reasoning: A crash that stops the team from working is a technical bug with high urgency.
Category: Technical
Priority: High

Example 3:
Message: "I forgot my password and did not get the reset link."
Reasoning: Not being able to log in is an account access issue with medium urgency.
Category: Access/Account
Priority: Medium

Example 4:
Message: "What are your business hours and do you have a user guide?"
Reasoning: Asking for basic info is a general question with low urgency.
Category: General
Priority: Low

Now classify this message:
Message: "{ticket}"
"""

TICKETS = [
    "Can you send me last month's invoice?",
    "The dashboard chart does not load on my laptop.",
    "Please add my new teammate to our workspace.",
    "Do you offer student discounts?",
    "WHY IS NOTHING WORKING?! I AM SO MAD AND THIS IS SO CONFUSING!!",
    "I am locked out of my account AND I see a surprise charge on my bill!",
]


def classify_ticket(ticket_text: str) -> str:
    full_prompt = PROMPT_TEMPLATE.format(ticket=ticket_text)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=full_prompt,
    )
    return response.text.strip()


def main():
    print("=== SUPPORT TICKET RESULTS ===\n")
    for number, ticket in enumerate(TICKETS, start=1):
        print(f"Ticket {number}: {ticket}")
        print(classify_ticket(ticket))
        print("-" * 45)


if __name__ == "__main__":
    main()