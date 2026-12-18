
import json

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.tools.job_search import search_jobs


def main() -> None:
    settings = get_settings()

    model = ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0,
        max_retries=1,
    )

    # Make the search tool available to Gemini.
    model_with_tools = model.bind_tools([search_jobs])

    messages = [
        HumanMessage(
            content=(
                "Search for 5 Python Developer job postings "
                "in Bengaluru, India using the available "
                "job-search tool. I need actual job postings, "
                "not general information. "
                "Use the tool with the appropriate arguments."
            )
        )
    ]

    print("Sending request to Gemini...")

    ai_message = model_with_tools.invoke(messages)

    print("\nGemini response received.")

    if not ai_message.tool_calls:
        print("Gemini did not request a tool call.")
        print("Response:", ai_message.content)
        return

    print("\nGemini requested these tool calls:")

    for tool_call in ai_message.tool_calls:
        print("Tool:", tool_call["name"])
        print("Arguments:", tool_call["args"])

        if tool_call["name"] != "search_jobs":
            raise ValueError("Unexpected tool requested by Gemini.")

    # Execute the tool calls returned by Gemini.
    messages.append(ai_message)

    for tool_call in ai_message.tool_calls:
        result = search_jobs.invoke(tool_call["args"])

        print("\nTool execution completed.")
        print("Total available:", result["total_available"])
        print("Returned:", result["returned_count"])

        messages.append(
            ToolMessage(
                content=json.dumps(result),
                tool_call_id=tool_call["id"],
            )
        )

    # Give the retrieved results back to Gemini.
    print("\nSending retrieved results back to Gemini...")

    final_response = model.invoke(messages)

    print("\nGemini's final response:")
    print(final_response.content)


if __name__ == "__main__":
    main()
