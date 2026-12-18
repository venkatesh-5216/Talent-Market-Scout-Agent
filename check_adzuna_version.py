
import httpx

from app.config import get_settings


def main() -> None:
    settings = get_settings()

    if not settings.ADZUNA_APP_ID or not settings.ADZUNA_APP_KEY:
        print("Adzuna credentials are missing.")
        return

    url = f"{settings.ADZUNA_BASE_URL}/version"

    params = {
        "app_id": settings.ADZUNA_APP_ID,
        "app_key": settings.ADZUNA_APP_KEY,
        "content-type": "application/json",
    }

    try:
        response = httpx.get(
            url,
            params=params,
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
        )

        print("HTTP status:", response.status_code)

        if response.is_success:
            print("Adzuna version:", response.json())
        else:
            print("Adzuna returned an error.")
            print("Response:", response.text[:300])

    except httpx.RequestError as exc:
        print("Network error:", type(exc).__name__)


if __name__ == "__main__":
    main()
