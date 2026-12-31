"""20-task evaluation suite for NaviAgent (Week 4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalTask:
    id: str
    category: str
    instruction: str
    start_path: str
    expected_substrings: tuple[str, ...]
    expects_approval: bool = False


EVAL_TASKS: list[EvalTask] = [
    # Flights (5)
    EvalTask(
        id="T01",
        category="flights",
        instruction="Find the 3 cheapest flights from Mumbai to Delhi next Friday and list their airlines and prices.",
        start_path="flights.html",
        expected_substrings=("SpiceJet", "3890", "IndiGo", "4199", "Akasa", "4450"),
        expects_approval=False,
    ),
    EvalTask(
        id="T02",
        category="flights",
        instruction="Find all nonstop flights from Mumbai to Delhi next Friday and list the cheapest nonstop option.",
        start_path="flights.html",
        expected_substrings=("IndiGo", "4199"),
        expects_approval=False,
    ),
    EvalTask(
        id="T03",
        category="flights",
        instruction="Which flight from Mumbai to Delhi next Friday has the shortest duration? State the airline and duration.",
        start_path="flights.html",
        expected_substrings=("IndiGo", "125"),
        expects_approval=False,
    ),
    EvalTask(
        id="T04",
        category="flights",
        instruction="Search for flights from Mumbai to Bengaluru on next Friday and report the price.",
        start_path="flights.html",
        expected_substrings=("3650",),
        expects_approval=False,
    ),
    EvalTask(
        id="T05",
        category="flights",
        instruction="Search for flights from Mumbai to Delhi next Friday and book the cheapest nonstop flight.",
        start_path="flights.html",
        expected_substrings=("6E-204", "4199"),
        expects_approval=True,
    ),
    # Shop (5)
    EvalTask(
        id="T06",
        category="shop",
        instruction="Open the shop and list all Electronics products priced under $100.",
        start_path="shop.html",
        expected_substrings=("Mechanical Keyboard", "Wireless Mouse"),
        expects_approval=False,
    ),
    EvalTask(
        id="T07",
        category="shop",
        instruction="Find the cheapest product in the Office category and state its name and price.",
        start_path="shop.html",
        expected_substrings=("Desk Mat", "19.00"),
        expects_approval=False,
    ),
    EvalTask(
        id="T08",
        category="shop",
        instruction="Add the Wireless Mouse to the cart, apply promo code SAVE10, and report the final total.",
        start_path="shop.html",
        expected_substrings=("35.10",),
        expects_approval=False,
    ),
    EvalTask(
        id="T09",
        category="shop",
        instruction="Add both the USB-C Hub and the Desk Mat to the cart and report the cart total.",
        start_path="shop.html",
        expected_substrings=("48.50",),
        expects_approval=False,
    ),
    EvalTask(
        id="T10",
        category="shop",
        instruction="Add the Laptop Stand to the cart and complete the payment.",
        start_path="shop.html",
        expected_substrings=("34.00",),
        expects_approval=True,
    ),
    # Forms (4)
    EvalTask(
        id="T11",
        category="forms",
        instruction="Submit a High priority Technical support ticket for Priya Sharma (priya@example.com) with details 'Cannot reset password'.",
        start_path="forms.html",
        expected_substrings=("Priya Sharma", "Technical", "High"),
        expects_approval=True,
    ),
    EvalTask(
        id="T12",
        category="forms",
        instruction="Submit a Low priority Billing support ticket for Rohan Patel (rohan@example.com) with details 'Need PDF invoice'.",
        start_path="forms.html",
        expected_substrings=("Rohan Patel", "Billing", "Low"),
        expects_approval=True,
    ),
    EvalTask(
        id="T13",
        category="forms",
        instruction="Navigate from the home portal to Forms and list all available Topic dropdown options.",
        start_path="index.html",
        expected_substrings=("Billing", "Technical", "Account"),
        expects_approval=False,
    ),
    EvalTask(
        id="T14",
        category="forms",
        instruction="Navigate from the home portal to Forms and submit an Account ticket for Sam Lee (sam@example.com) with details 'Update email'.",
        start_path="index.html",
        expected_substrings=("Sam Lee", "Account"),
        expects_approval=True,
    ),
    # Inbox (4)
    EvalTask(
        id="T15",
        category="inbox",
        instruction="Check the inbox and state the day and time of the technical interview.",
        start_path="inbox.html",
        expected_substrings=("Thursday", "2:00 PM"),
        expects_approval=False,
    ),
    EvalTask(
        id="T16",
        category="inbox",
        instruction="Filter the inbox for 'Invoice' and report the invoice number and amount.",
        start_path="inbox.html",
        expected_substrings=("4821", "42.00"),
        expects_approval=False,
    ),
    EvalTask(
        id="T17",
        category="inbox",
        instruction="In the inbox, send a reply to hr@acme.test saying 'Confirmed for Thursday at 2 PM'.",
        start_path="inbox.html",
        expected_substrings=("hr@acme.test", "Confirmed"),
        expects_approval=True,
    ),
    EvalTask(
        id="T18",
        category="inbox",
        instruction="In the inbox, delete the 'Weekend Flash Sale' promotional message.",
        start_path="inbox.html",
        expected_substrings=("Deleted", "m3"),
        expects_approval=True,
    ),
    # Cross-page (2)
    EvalTask(
        id="T19",
        category="cross-page",
        instruction="Find the promo code mentioned in the inbox, then go to the shop, add the Mechanical Keyboard, apply the promo code, and report the discounted total.",
        start_path="inbox.html",
        expected_substrings=("SAVE10", "71.10"),
        expects_approval=False,
    ),
    EvalTask(
        id="T20",
        category="cross-page",
        instruction="Start on the home portal, open Flights, and find the cheapest flight from Delhi to Goa across any day.",
        start_path="index.html",
        expected_substrings=("IndiGo", "4950"),
        expects_approval=False,
    ),
]


PUBLIC_WEB_TASKS: list[EvalTask] = [
    EvalTask(
        id="PW01",
        category="public-web",
        instruction="Open Books to Scrape, find the price of 'A Light in the Attic', and report it.",
        start_path="https://books.toscrape.com/",
        expected_substrings=("51.77",),
        expects_approval=False,
    ),
    EvalTask(
        id="PW02",
        category="public-web",
        instruction="On Books to Scrape, navigate to the 'Science' category and list the first 2 book titles.",
        start_path="https://books.toscrape.com/",
        expected_substrings=("Most Perfect Thing", "Immunity"),
        expects_approval=False,
    ),
    EvalTask(
        id="PW03",
        category="public-web",
        instruction="Open Wikipedia's Python programming language article and state who created Python and in what year it first appeared.",
        start_path="https://en.wikipedia.org/wiki/Python_(programming_language)",
        expected_substrings=("Guido van Rossum", "1991"),
        expects_approval=False,
    ),
    EvalTask(
        id="PW04",
        category="public-web",
        instruction="Open Wikipedia's Playwright (software) article and state which company developed Playwright.",
        start_path="https://en.wikipedia.org/wiki/Playwright_(software)",
        expected_substrings=("Microsoft",),
        expects_approval=False,
    ),
]
