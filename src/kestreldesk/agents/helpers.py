# helpers.py
#
# Small text helpers used by the graph nodes. None of them call an LLM or
# an API, so they are fast, free and easy to test.

from langchain_core.messages import AIMessage, HumanMessage

from kestreldesk.tickets.jira_client import is_valid_email


# Words that mean "yes" or "no" when the employee answers a confirmation question
YES_WORDS = ["yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "please", "confirm",
             "confirmed", "correct", "proceed", "absolutely", "definitely"]
YES_PHRASES = ["go ahead", "do it", "create it", "sounds good", "looks good", "that's fine", "go for it"]

NO_WORDS = ["no", "n", "nope", "nah", "cancel", "stop", "don't", "dont", "abort"]
NO_PHRASES = ["do not", "not now", "no thanks", "never mind", "nevermind", "forget it"]

# If the answer contains one of these, the employee probably wants to change the draft
CHANGE_WORDS = ["change", "but", "instead", "update", "edit", "add", "make", "set",
                "priority", "summary", "description", "category", "should", "rather"]

# Words that don't help to tell tickets apart
TICKET_STOP_WORDS = ["the", "and", "for", "with", "my", "your", "our", "ticket", "tickets",
                     "issue", "issues", "problem", "status", "update", "updates", "any",
                     "did", "anyone", "look", "looked", "what", "about", "how", "has",
                     "have", "been", "was", "is", "are", "there", "from", "that", "this",
                     "one", "can", "you", "please", "tell", "check", "request"]


def split_into_words(text, keep_dashes=False):
    """
    Lowercase the text and split it into words.
    Punctuation becomes a space. With keep_dashes=True, "IT-12" stays one word.
    Apostrophes are kept, so "don't" stays one word.
    """
    clean = ""
    for character in text.lower():
        if character.isalnum() or character == "'":
            clean = clean + character
        elif keep_dashes and character == "-":
            clean = clean + character
        else:
            clean = clean + " "
    return clean.split()


def find_email_in_text(text):
    """
    Return the first valid email address in the text (lowercase), or "" if there is none.
    Example: "Sure, it's Jane.Doe@kestrelcloud.com." -> "jane.doe@kestrelcloud.com"
    """
    if text is None:
        return ""

    for piece in text.split():
        # Remove punctuation stuck to the start or end, like "(" or "." or ","
        piece = piece.strip(".,;:!?()[]{}<>\"'")
        if "@" in piece and is_valid_email(piece):
            return piece.lower()

    return ""


def yes_or_no(text):
    """
    Decide what the employee meant when we asked "Shall I go ahead?".
    Returns "yes", "no" or "other" (other = they want to change something).
    """
    if text is None:
        return "other"

    words = split_into_words(text)
    padded = " " + " ".join(words) + " "

    # An explicit yes word ("yes", "sure") is stronger than a phrase ("create it"),
    # so "don't create it" is a no, even though it contains "create it".
    said_yes_word = False
    for word in YES_WORDS:
        if word in words:
            said_yes_word = True

    said_yes = said_yes_word
    for phrase in YES_PHRASES:
        if " " + phrase + " " in padded:
            said_yes = True

    said_no = False
    for word in NO_WORDS:
        if word in words:
            said_no = True
    for phrase in NO_PHRASES:
        if " " + phrase + " " in padded:
            said_no = True

    wants_change = False
    for word in CHANGE_WORDS:
        if word in words:
            wants_change = True

    if said_no and not said_yes_word:
        return "no"
    if said_yes and not said_no and not wants_change:
        return "yes"
    return "other"


def simplify_word(word):
    """Treat "laptops" and "laptop" as the same word."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def pick_ticket(text, tickets, allow_numbers=False):
    """
    Work out which ticket the employee means. Returns the ticket, or None.

    We try, in this order:
      1. a ticket key in the text, e.g. "IT-2"
      2. (only if allow_numbers) a position, e.g. "2" or "the second one"
      3. words from a ticket's summary, e.g. "my VPN issue" -> "VPN disconnects every hour"
    """
    if text is None or len(tickets) == 0:
        return None

    words = split_into_words(text, keep_dashes=True)

    # 1. A ticket key
    for ticket in tickets:
        if ticket["key"].lower() in words:
            return ticket

    # 2. A position in the list we showed
    if allow_numbers:
        positions = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        chosen_position = 0
        for word in words:
            if word.isdigit():
                chosen_position = int(word)
            elif word in positions:
                chosen_position = positions[word]
            elif word == "last":
                chosen_position = len(tickets)
        if chosen_position >= 1 and chosen_position <= len(tickets):
            return tickets[chosen_position - 1]

    # 3. Words from the summary. Only pick a ticket if it matches better than all others.
    text_words = []
    for word in split_into_words(text):
        if word not in TICKET_STOP_WORDS and len(word) >= 3:
            text_words.append(simplify_word(word))

    best_ticket = None
    best_score = 0
    tie = False
    for ticket in tickets:
        score = 0
        for word in split_into_words(ticket["summary"]):
            if simplify_word(word) in text_words:
                score = score + 1
        if score > best_score:
            best_ticket = ticket
            best_score = score
            tie = False
        elif score == best_score and score > 0:
            tie = True

    if best_score > 0 and not tie:
        return best_ticket
    return None


def short_date(jira_date):
    """'2026-11-28T10:00:00.000+0530' -> '2026-11-28'"""
    if jira_date is None:
        return ""
    return jira_date[:10]


def format_ticket_list(tickets):
    """A numbered list of tickets, one per line."""
    lines = []
    for i in range(len(tickets)):
        ticket = tickets[i]
        lines.append(
            str(i + 1) + ". " + ticket["key"] + ": " + ticket["summary"]
            + " (Status: " + ticket["status"] + ", raised " + short_date(ticket["created"]) + ")"
        )
    return "\n".join(lines)


def format_ticket_details(details):
    """The status of one ticket, with the latest updates from the support team."""
    text = (
        "**" + details["key"] + ": " + details["summary"] + "**\n"
        + "Status: " + details["status"]
    )
    if details.get("priority"):
        text = text + " | Priority: " + details["priority"]
    text = text + "\n"

    comments = details.get("comments", [])
    if len(comments) == 0:
        text = text + "No updates from the support team yet.\n"
    else:
        text = text + "Latest updates from the support team:\n"
        for comment in comments:
            text = text + "- (" + short_date(comment["created"]) + ") " + comment["text"] + "\n"

    text = text + "Link: " + details["url"]
    return text


def format_draft(draft, email):
    """Show the ticket we are about to create, so the employee can confirm it."""
    return (
        "Here is the ticket I will create for you:\n"
        + "- Title: " + draft["summary"] + "\n"
        + "- Description: " + draft["description"] + "\n"
        + "- Category: " + draft["category"] + "\n"
        + "- Priority: " + draft["priority"] + "\n"
        + "- Email: " + email
    )


def format_sources(citations):
    """'Sources: Leave Policy > Sick leave; ...' (each source listed once)."""
    names = []
    for citation in citations:
        name = citation["title"] + " > " + citation["section"]
        if name not in names:
            names.append(name)
    if len(names) == 0:
        return ""
    return "Sources: " + "; ".join(names)


def conversation_as_text(messages, last_n=10):
    """
    The last few messages as plain text, for prompts:
        Employee: ...
        KestrelDesk: ...
    """
    if messages is None:
        return ""

    lines = []
    for message in messages[-last_n:]:
        text = str(message.content)
        if len(text) > 1000:
            text = text[:1000] + "..."
        if isinstance(message, HumanMessage):
            lines.append("Employee: " + text)
        elif isinstance(message, AIMessage):
            lines.append("KestrelDesk: " + text)
    return "\n".join(lines)


def latest_user_message(messages):
    """The text of the newest message from the employee ("" if there is none)."""
    if messages is None:
        return ""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""
