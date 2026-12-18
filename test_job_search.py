
from app.tools.job_search import search_jobs


def main() -> None:
    print("Testing LangChain Adzuna tool...")

    result = search_jobs.invoke(
        {
            "query": "Python Developer",
            "location": "Bengaluru",
            "results_per_page": 5,
            "page": 1,
        }
    )

    print("\nTool execution successful.")
    print("Total available:", result["total_available"])
    print("Returned:", result["returned_count"])

    for index, posting in enumerate(result["postings"], start=1):
        print(f"\nJob {index}")
        print("Title:", posting["title"])
        print("Company:", posting["company"])
        print("Location:", posting["location"])
        print("URL:", posting["source_url"])


if __name__ == "__main__":
    main()
