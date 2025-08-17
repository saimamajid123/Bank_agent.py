from dotenv import load_dotenv
import os
load_dotenv()

from agents import Agent, Runner, function_tool, RunContextWrapper, enable_verbose_stdout_logging, ModelSettings
from pydantic import BaseModel

enable_verbose_stdout_logging()

# -----------------------
# Load API Key
# -----------------------
GIMINE_API_KEY = os.getenv("GIMINE_API_KEY")
if not GIMINE_API_KEY:
    raise ValueError("⚠️ GIMINE_API_KEY not found in .env file")


# -----------------------
# User Context
# -----------------------
class User(BaseModel):
    name: str
    id: str


# -----------------------
# Mock Library Books
# -----------------------
books = {
    "9780596517748": {"title": "JavaScript: The Good Parts", "author": "Douglas Crockford", "available": 0},
    "9780262035613": {"title": "Introduction to Algorithms", "author": "Cormen et al.", "available": 2},
    "9780062316097": {"title": "Sapiens", "author": "Yuval Noah Harari", "available": 1},
}


# -----------------------
# Tools
# -----------------------
@function_tool()
def search_books(query: str) -> str:
    """Search books by title or author."""
    results = [
        f"{isbn}: {info['title']} by {info['author']} (Available: {info['available']})"
        for isbn, info in books.items()
        if query.lower() in info['title'].lower() or query.lower() in info['author'].lower()
    ]
    return "\n".join(results) if results else "No books found."


@function_tool()
def check_availability(isbn: str) -> str:
    """Check how many copies are available for a given ISBN."""
    if isbn in books:
        info = books[isbn]
        return f"{info['title']} (ISBN {isbn}) - Available: {info['available']}"
    return "Book not found."


@function_tool()
def borrow_book(userId: str, isbn: str) -> str:
    """Borrow a book for 14 days if available."""
    if isbn not in books:
        return "Book not found."
    if books[isbn]["available"] < 1:
        return f"Sorry, {books[isbn]['title']} is not available."
    books[isbn]["available"] -= 1
    return f"{books[isbn]['title']} issued to user {userId}. Please return within 14 days."


# -----------------------
# Dynamic Instructions
# -----------------------
def dynamic_instruction(ctx: RunContextWrapper[User], agent: Agent):
    return f"You are a helpful Library Assistant. The user is {ctx.context.name}. Help them search, check availability, or borrow books."


# -----------------------
# Agent Setup
# -----------------------
library_agent = Agent(
    name="Library Assistant",
    instructions=dynamic_instruction,
    tools=[search_books, check_availability, borrow_book],
    model_settings=ModelSettings(
        temperature=0.2,
        tool_choice="required",   # force tool usage
        max_tokens=800,
    ),
    reset_tool_choice=False,
    tool_use_behavior="run_llm_again"
)


# -----------------------
# Run Example
# -----------------------
user_context = User(name="Ali", id="U123")

result = Runner.run_sync(
    library_agent,
    "Search programming books and borrow Introduction to Algorithms",
    context=user_context,
    max_turns=3,
    api_key=GIMINE_API_KEY   # <-- yahan se key pass ho rahi hai
)

print("\n=== Assistant Reply ===")
print(result.final_output)


def main():
    print("Hello from bank-agent-py!")


if __name__ == "__main__":
    main()
