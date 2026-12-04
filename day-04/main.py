import json
import os
from enum import Enum

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Load environment variables from .env if present
load_dotenv()


class PrimaryDomain(str, Enum):
    BACKEND = "Backend"
    FRONTEND = "Frontend"
    AI_ML = "AI/ML"
    CLOUD_DEVOPS = "Cloud/DevOps"
    OTHER = "Other"


class CandidateProfile(BaseModel):
    name: str = Field(description="Full name of the candidate")
    email: str = Field(description="Email address of the candidate")
    skills: list[str] = Field(description="List of technical or relevant skills")
    experience_years: float = Field(description="Total years of work experience as a float")
    primary_domain: PrimaryDomain = Field(
        description="Primary engineering or tech domain of the candidate"
    )


def parse_resume(client: genai.Client, resume_text: str) -> CandidateProfile:
    prompt = f"""
    Extract the candidate's profile information from the resume text below.
    If experience is mentioned in months (e.g., 18 months), convert it to years (e.g., 1.5).
    If exact experience is unclear, estimate reasonably as a float such as 0.0.

    Resume:
    {resume_text}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CandidateProfile,
        ),
    )

    # Validate and return a CandidateProfile instance
    if response.parsed is not None:
        return response.parsed
    return CandidateProfile.model_validate_json(response.text)


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment variables."
        )

    client = genai.Client()

    sample_resumes = [
        (
            "Sample 1 (Clean)",
            """
            Name: Ananya Rao
            Email: ananya.rao@example.com
            Experience: 3.5 years
            Primary Focus: Building REST APIs and microservices
            Skills: Python, FastAPI, PostgreSQL, Docker, Redis
            """,
        ),
        (
            "Sample 2 (Messy / Unstructured)",
            """
            hey!! ping me at rohan.k_dev@mail.com or call whenever... worked ~2 yrs doing react stuff,
            tailwind, nextjs, some typescript & figma handoffs. mostly frontend dev here!
            """,
        ),
        (
            "Sample 3 (Noisy / Mixed Format)",
            """
            *** CURRICULUM VITAE ***
            Candidate -> Meera Nair | meera.nair.ml@example.org
            Exp: 18 months working on PyTorch models, NLP pipelines, HuggingFace, and SQL.
            Looking for AI/ML roles.
            """,
        ),
    ]

    for label, text in sample_resumes:
        print(f"=== {label} ===")
        profile = parse_resume(client, text)
        print(json.dumps(profile.model_dump(mode="json"), indent=2))
        print()


if __name__ == "__main__":
    main()