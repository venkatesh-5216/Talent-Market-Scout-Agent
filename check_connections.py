import asyncio

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings


def check_gemini() -> None:
    settings = get_settings()

    print("\nChecking Gemini connection...")

    if not settings.GEMINI_API_KEY:
        print("FAILED: Gemini API key is missing.")
        return

    try:
        model = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0,
            max_retries=1,
        )

        response = model.invoke(
            "Reply with exactly: Gemini connection successful."
        )

        print("SUCCESS: Gemini responded.")
        print(f"Response: {response.content}")

    except Exception as exc:
        print(f"FAILED: Gemini connection error: {exc}")


async def check_adzuna() -> None:
    settings = get_settings()

    print("\nChecking Adzuna connection...")

    if not settings.ADZUNA_APP_ID or not settings.ADZUNA_APP_KEY:
        print("FAILED: Adzuna credentials are missing.")
        return

    url = (
        f"{settings.ADZUNA_BASE_URL}/jobs/"
        f"{settings.ADZUNA_COUNTRY}/search/1"
    )

    params = {
        "app_id": settings.ADZUNA_APP_ID,
        "app_key": settings.ADZUNA_APP_KEY,
        "results_per_page": 1,
        "what": "Python developer",
        "where": "Bangalore",
        "content-type": "application/json",
    }

    try:
        async with httpx.AsyncClient(
            timeout=settings.REQUEST_TIMEOUT_SECONDS
        ) as client:

            response = await client.get(
                url,
                params=params,
            )

            response.raise_for_status()

            data = response.json()

            print("SUCCESS: Adzuna API responded.")
            print(f"Total matching results: {data.get('count', 0)}")

            results = data.get("results", [])

            if results:
                job = results[0]

                print(f"Sample title: {job.get('title')}")
                print(
                    "Sample company: "
                    f"{job.get('company', {}).get('display_name')}"
                )

            else:
                print(
                    "API connected, but this particular query "
                    "returned no postings."
                )

    except httpx.HTTPStatusError as exc:
        print(
            f"FAILED: Adzuna returned HTTP "
            f"{exc.response.status_code}."
        )
        print(exc.response.text[:500])

    except httpx.RequestError as exc:
        print(f"FAILED: Adzuna network error: {exc}")

    except ValueError:
        print("FAILED: Adzuna returned invalid JSON.")


async def main() -> None:
    check_gemini()
    await check_adzuna()


if __name__ == "__main__":
    asyncio.run(main())