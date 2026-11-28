# jira_client.py
#
# Everything that talks to Jira Cloud lives in this file:
#   - create_ticket()          create a new ticket for an employee
#   - find_tickets_by_email()  list an employee's tickets
#   - get_ticket_details()     status, priority and latest comments of one ticket
#   - add_comment(), move_ticket()  used by scripts/seed_jira.py to make demo data
#
# How we know whose ticket it is:
# every ticket is created by OUR Jira account, so Jira's "reporter" is always us.
# So we put a label like "requester_jane_doe_company_com" on the ticket (and the
# email in the description), and search by that label.
#
# Errors: every request goes through jira_request(), which turns problems into
# one of three errors that the agents can handle:
#   JiraUnavailableError  -> network problem, timeout, or Jira is down (5xx / 429)
#   JiraAuthError         -> wrong email / API token (401 / 403)
#   JiraError             -> anything else (for example, a ticket that doesn't exist)

import time

import requests

from kestreldesk.config import get_settings


# How long to wait for Jira before giving up (seconds)
REQUEST_TIMEOUT = 10

# If Jira is unavailable, try again this many extra times
RETRIES = 2

# Seconds to wait before each retry (we wait longer each time)
RETRY_WAITS = [1, 3]

# The PDF asks for Low / Medium / High / Critical.
# Our Jira project has Lowest / Low / Medium / High / Highest.
PRIORITY_NAMES = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "critical": "Highest",
}

# Jira doesn't allow a summary longer than 255 characters
MAX_SUMMARY_LENGTH = 255

# How many comments get_ticket_details() returns
LATEST_COMMENTS = 3


# ---------- Errors ----------

class JiraError(Exception):
    """Something went wrong when talking to Jira."""
    pass


class JiraUnavailableError(JiraError):
    """Jira can't be reached right now (network problem, timeout, or Jira is down)."""
    pass


class JiraAuthError(JiraError):
    """Jira rejected our email / API token."""
    pass


# ---------- Small helpers ----------

def make_requester_label(email):
    """
    Turn an email into a label we can put on a ticket and search for.
    Example: "Jane.Doe@Company.com" -> "requester_jane_doe_company_com"
    """
    label = "requester_"
    for character in email.strip().lower():
        if character.isalnum():
            label = label + character
        else:
            label = label + "_"
    return label


def make_ticket_url(key):
    """The link an employee can open to see the ticket, e.g. .../browse/IT-12"""
    settings = get_settings()
    return settings.jira_base_url + "/browse/" + key


def text_to_adf(text):
    """
    Jira's API wants descriptions and comments in "Atlassian Document Format"
    (ADF), not plain text. Each line of our text becomes one paragraph.
    """
    paragraphs = []

    for line in text.split("\n"):
        if line.strip() == "":
            # An empty paragraph (Jira doesn't accept a text node with "")
            paragraphs.append({"type": "paragraph", "content": []})
        else:
            paragraphs.append({
                "type": "paragraph",
                "content": [{"type": "text", "text": line}],
            })

    return {"type": "doc", "version": 1, "content": paragraphs}


def adf_to_text(node):
    """
    The opposite of text_to_adf(): get the plain text out of an ADF document.

    ADF is a tree: a "doc" contains paragraphs, a paragraph contains text
    pieces, and so on. This function calls itself for each child node
    (this is called "recursion") and joins all the text together.
    """
    if node is None:
        return ""

    # Some old comments are plain text instead of ADF
    if isinstance(node, str):
        return node

    # A piece of text: just return it
    if node.get("type") == "text":
        return node.get("text", "")

    # A line break inside a paragraph
    if node.get("type") == "hardBreak":
        return "\n"

    # Anything else: collect the text of all its children
    pieces = []
    for child in node.get("content", []):
        pieces.append(adf_to_text(child))

    # Put paragraphs on separate lines, everything else side by side
    if node.get("type") == "doc":
        return "\n".join(pieces).strip()
    return "".join(pieces)


def is_valid_email(email):
    """A simple check: something@something.something, with no spaces."""
    if email is None:
        return False

    email = email.strip()
    if " " in email or email.count("@") != 1:
        return False

    name, domain = email.split("@")
    if name == "" or "." not in domain:
        return False
    if domain.startswith(".") or domain.endswith("."):
        return False
    return True


def is_valid_ticket_key(key):
    """Check that a key looks like one of OUR tickets, e.g. "IT-12"."""
    settings = get_settings()
    prefix = settings.jira_project_key + "-"

    if key is None or not key.startswith(prefix):
        return False

    number_part = key[len(prefix):]
    return number_part.isdigit()


# ---------- The one function that sends requests to Jira ----------

def jira_request(method, path, json_body=None, params=None):
    """
    Send one request to Jira and return the JSON reply (or None if the reply is empty).

    method: "GET", "POST", ...
    path:   for example "/rest/api/3/issue"

    Retries when Jira is unavailable, and raises one of our error types
    when something goes wrong.
    """
    settings = get_settings()
    url = settings.jira_base_url + path
    auth = (settings.jira_email, settings.jira_api_token.get_secret_value())

    last_problem = ""

    for attempt in range(RETRIES + 1):
        # Wait before a retry (not before the first try)
        if attempt > 0:
            time.sleep(RETRY_WAITS[attempt - 1])

        try:
            response = requests.request(
                method,
                url,
                auth=auth,
                json=json_body,
                params=params,
                headers={"Accept": "application/json"},
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.Timeout:
            last_problem = "Jira did not answer within " + str(REQUEST_TIMEOUT) + " seconds"
            continue
        except requests.exceptions.ConnectionError:
            last_problem = "Could not connect to Jira"
            continue

        status = response.status_code

        # Jira is down or busy: try again
        if status >= 500 or status == 429:
            last_problem = "Jira returned status " + str(status)
            continue

        # Wrong email or token: trying again won't help
        if status == 401 or status == 403:
            raise JiraAuthError("Jira rejected our credentials (status " + str(status) + ")")

        # Any other error (for example 404 = not found)
        if status >= 400:
            raise JiraError("Jira returned status " + str(status) + ": " + response.text[:300])

        # Success. Some replies (like 204 "No Content") have no body.
        if response.text.strip() == "":
            return None

        try:
            return response.json()
        except ValueError:
            raise JiraError("Jira returned a reply that is not JSON")

    # All attempts failed
    raise JiraUnavailableError(last_problem)


# ---------- Creating a ticket ----------

def create_ticket(email, summary, description, category="IT", priority="Medium"):
    """
    Create a ticket and return {"key": "IT-12", "url": "https://.../browse/IT-12"}.

    category: "IT" or "HR" (stored as a label)
    priority: "Low", "Medium", "High" or "Critical"
    """
    # Check the input first, so we never send a half-empty ticket to Jira
    if not is_valid_email(email):
        raise ValueError("A valid employee email is required to create a ticket")
    if summary is None or summary.strip() == "":
        raise ValueError("A ticket summary is required")
    if description is None or description.strip() == "":
        raise ValueError("A ticket description is required")

    email = email.strip().lower()
    summary = summary.strip()
    # Jira summaries can't contain line breaks or be longer than 255 characters
    summary = summary.replace("\n", " ")
    if len(summary) > MAX_SUMMARY_LENGTH:
        summary = summary[:MAX_SUMMARY_LENGTH - 3] + "..."

    if category is None or category.strip().upper() not in ["IT", "HR"]:
        category = "IT"
    category = category.strip().upper()

    jira_priority = "Medium"
    if priority is not None and priority.strip().lower() in PRIORITY_NAMES:
        jira_priority = PRIORITY_NAMES[priority.strip().lower()]

    # The employee's email goes at the top of the description, so the support
    # person can see who to contact
    full_description = (
        "Requested by: " + email + "\n"
        + "Category: " + category + "\n"
        + "\n"
        + description.strip()
    )

    settings = get_settings()
    body = {
        "fields": {
            "project": {"key": settings.jira_project_key},
            "issuetype": {"name": "Task"},
            "summary": summary,
            "description": text_to_adf(full_description),
            "priority": {"name": jira_priority},
            "labels": [
                "kestreldesk",
                make_requester_label(email),
                "category_" + category.lower(),
            ],
        }
    }

    reply = jira_request("POST", "/rest/api/3/issue", json_body=body)
    if reply is None or "key" not in reply:
        raise JiraError("Jira did not return a ticket key")

    key = reply["key"]
    return {"key": key, "url": make_ticket_url(key)}


# ---------- Finding an employee's tickets ----------

def find_tickets_by_email(email, max_results=20):
    """
    Return the employee's tickets, newest first:
    [{"key", "summary", "status", "status_category", "priority", "created", "updated", "url"}, ...]

    Returns an empty list if they have no tickets.
    """
    if not is_valid_email(email):
        raise ValueError("A valid email is required to look up tickets")

    settings = get_settings()
    label = make_requester_label(email)

    # JQL is Jira's search language
    jql = (
        "project = " + settings.jira_project_key
        + ' AND labels = "' + label + '"'
        + " ORDER BY created DESC"
    )

    body = {
        "jql": jql,
        "maxResults": max_results,
        "fields": ["summary", "status", "priority", "created", "updated"],
    }
    reply = jira_request("POST", "/rest/api/3/search/jql", json_body=body)

    tickets = []
    if reply is None:
        return tickets

    for issue in reply.get("issues", []):
        tickets.append(simplify_issue(issue))

    return tickets


def simplify_issue(issue):
    """Pick out the fields we need from Jira's (very big) issue JSON."""
    fields = issue.get("fields", {})

    status = fields.get("status") or {}
    status_category = status.get("statusCategory") or {}
    priority = fields.get("priority") or {}

    return {
        "key": issue["key"],
        "summary": fields.get("summary", ""),
        "status": status.get("name", "Unknown"),
        # "To Do", "In Progress" or "Done": handy for "is it still open?"
        "status_category": status_category.get("name", "Unknown"),
        "priority": priority.get("name", ""),
        "created": fields.get("created", ""),
        "updated": fields.get("updated", ""),
        "url": make_ticket_url(issue["key"]),
    }


# ---------- Details of one ticket ----------

def get_ticket_details(key, email=None):
    """
    Return the details of one ticket, including the latest comments:
    {"key", "summary", "status", ..., "comments": [{"author", "created", "text"}, ...]}

    If email is given, we check the ticket belongs to that employee, so
    nobody can read someone else's ticket by guessing its key.
    """
    key = (key or "").strip().upper()
    if not is_valid_ticket_key(key):
        raise ValueError("'" + key + "' is not a valid ticket key")

    params = {"fields": "summary,status,priority,created,updated,labels"}
    issue = jira_request("GET", "/rest/api/3/issue/" + key, params=params)
    if issue is None:
        raise JiraError("Jira returned an empty reply for " + key)

    # Is this the employee's own ticket?
    if email is not None:
        labels = issue.get("fields", {}).get("labels", [])
        if make_requester_label(email) not in labels:
            # Same message as "not found", so we don't reveal that the ticket exists
            raise JiraError("Ticket " + key + " was not found for this email")

    details = simplify_issue(issue)

    # The latest comments, newest first
    comment_params = {"orderBy": "-created", "maxResults": LATEST_COMMENTS}
    reply = jira_request("GET", "/rest/api/3/issue/" + key + "/comment", params=comment_params)

    comments = []
    if reply is not None:
        for comment in reply.get("comments", []):
            author = comment.get("author") or {}
            comments.append({
                "author": author.get("displayName", "Support team"),
                "created": comment.get("created", ""),
                "text": adf_to_text(comment.get("body")),
            })

    details["comments"] = comments
    return details


# ---------- Used by the seed script to make demo data ----------

def add_comment(key, text):
    """Add a comment to a ticket (as our Jira account, i.e. the 'support team')."""
    jira_request("POST", "/rest/api/3/issue/" + key + "/comment", json_body={"body": text_to_adf(text)})


def move_ticket(key, status_name):
    """
    Move a ticket to another status, e.g. "In Progress" or "Done".

    Jira doesn't let us set the status directly: we have to find the
    "transition" (the arrow on the board) that leads to that status.
    """
    reply = jira_request("GET", "/rest/api/3/issue/" + key + "/transitions")
    if reply is None:
        raise JiraError("Jira returned no transitions for " + key)

    for transition in reply.get("transitions", []):
        target = transition.get("to") or {}
        if target.get("name", "").lower() == status_name.lower():
            jira_request(
                "POST",
                "/rest/api/3/issue/" + key + "/transitions",
                json_body={"transition": {"id": transition["id"]}},
            )
            return

    raise JiraError("Ticket " + key + " can't be moved to '" + status_name + "'")
