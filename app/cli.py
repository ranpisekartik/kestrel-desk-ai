# cli.py
#
# Chat with KestrelDesk in the terminal.
#
#     python app/cli.py
#
# Type "quit" (or press Ctrl+C) to stop.

import logging

from kestreldesk.agents.chat import new_session, send_message


def main():
    # Only show warnings and errors from the libraries, not every detail
    logging.basicConfig(level=logging.WARNING)

    print()
    print("KestrelDesk - IT & HR help desk for Kestrel Cloud")
    print("Ask me an IT or HR question, raise a ticket, or check a ticket's status.")
    print("Type 'quit' to exit.")
    print()

    session = new_session()

    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if text.strip().lower() in ["quit", "exit"]:
            break

        reply = send_message(session, text)
        print()
        print("KestrelDesk:", reply)
        print()

    print("Goodbye!")


main()
