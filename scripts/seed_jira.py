# seed_jira.py
#
# Creates demo tickets in Jira, so the "ticket status" flow has something
# to find (the requirements say pre-populating tickets for testing is expected).
#
#   jane.doe@kestrelcloud.com    -> 2 tickets (to test "list them and let the employee choose")
#   arjun.mehta@kestrelcloud.com -> 1 ticket
#   any other email              -> no tickets (to test "no tickets found")
#
# Safe to run more than once: employees who already have tickets are skipped.
#
#     python scripts/seed_jira.py

from kestreldesk.tickets.jira_client import (
    JiraError,
    add_comment,
    create_ticket,
    find_tickets_by_email,
    move_ticket,
)


DEMO_TICKETS = [
    {
        "email": "jane.doe@kestrelcloud.com",
        "summary": "Monitor flickering",
        "description": "Employee reports that their monitor has been flickering for the past two days.",
        "category": "IT",
        "priority": "Medium",
        "comments": ["Replacement monitor ordered, delivery by Thursday."],
        "status": "In Progress",
    },
    {
        "email": "jane.doe@kestrelcloud.com",
        "summary": "VPN disconnects every hour",
        "description": "Employee's VPN connection drops roughly every hour when working from home.",
        "category": "IT",
        "priority": "High",
        "comments": [
            "Looks like the home router closes idle connections. Asked the employee to update the router firmware.",
            "Employee confirmed the VPN has been stable for 3 days after the update. Closing this ticket.",
        ],
        "status": "Done",
    },
    {
        "email": "arjun.mehta@kestrelcloud.com",
        "summary": "Payslip for October missing",
        "description": "Employee cannot find the October payslip in KestrelHub.",
        "category": "HR",
        "priority": "Low",
        "comments": [],
        "status": "Backlog",
    },
]


def move_to_status(key, status):
    """
    Move a ticket to a status. New tickets start in "Backlog".

    Some Jira workflows only allow one step at a time, so if the direct
    move isn't allowed we go through "Selected for development" first.
    """
    if status == "Backlog":
        return

    try:
        move_ticket(key, status)
    except JiraError:
        move_ticket(key, "Selected for development")
        move_ticket(key, status)


def main():
    # Find which demo employees already have tickets, so we don't make duplicates
    emails_already_seeded = []
    for ticket in DEMO_TICKETS:
        email = ticket["email"]
        if email in emails_already_seeded:
            continue
        if len(find_tickets_by_email(email)) > 0:
            emails_already_seeded.append(email)
            print("Skipping", email, "(already has tickets)")

    for ticket in DEMO_TICKETS:
        if ticket["email"] in emails_already_seeded:
            continue

        created = create_ticket(
            ticket["email"],
            ticket["summary"],
            ticket["description"],
            ticket["category"],
            ticket["priority"],
        )
        key = created["key"]

        for comment in ticket["comments"]:
            add_comment(key, comment)

        move_to_status(key, ticket["status"])

        print("Created", key, "|", ticket["status"].ljust(11), "|", ticket["email"], "|", ticket["summary"])
        print("   ", created["url"])

    print()
    print("Done. Check the tickets with:")
    for email in ["jane.doe@kestrelcloud.com", "arjun.mehta@kestrelcloud.com"]:
        tickets = find_tickets_by_email(email)
        print(" ", email, "->", len(tickets), "ticket(s)")
        for ticket in tickets:
            print("     ", ticket["key"], "|", ticket["status"], "|", ticket["summary"])


main()
