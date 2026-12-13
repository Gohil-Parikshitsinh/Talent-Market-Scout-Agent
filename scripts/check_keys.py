"""Sanity check: one Gemini call + one Adzuna call, each prints OK or fails loudly."""
import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()


def check_gemini() -> None:
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.environ.get("GOOGLE_API_KEY")
    models = [m.strip() for m in os.environ.get("LLM_MODELS", "gemini-2.0-flash").split(",") if m.strip()]
    model = models[0] if models else "gemini-2.0-flash"
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not set")

    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key)
    response = llm.invoke("Reply with the single word: OK")
    content = response.content
    if isinstance(content, list):  # newer Gemini models return content parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    print(f"Gemini ({model}): OK — {content.strip()!r}")


def check_adzuna() -> None:
    app_id = os.environ.get("ADZUNA_APP_ID")
    app_key = os.environ.get("ADZUNA_APP_KEY")
    country = os.environ.get("ADZUNA_COUNTRY", "in")
    if not app_id or not app_key:
        raise RuntimeError("ADZUNA_APP_ID / ADZUNA_APP_KEY not set")

    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": 1}
    resp = httpx.get(url, params=params, timeout=10.0)
    resp.raise_for_status()
    count = resp.json().get("count", "unknown")
    print(f"Adzuna ({country}): OK — {count} jobs visible for a blank search")


def main() -> int:
    try:
        check_gemini()
    except Exception as e:
        print(f"Gemini check FAILED: {e}", file=sys.stderr)
        return 1

    try:
        check_adzuna()
    except Exception as e:
        print(f"Adzuna check FAILED: {e}", file=sys.stderr)
        return 1

    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
