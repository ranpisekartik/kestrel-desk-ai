# chunking.py
#
# This file reads the knowledge base (the Markdown files in data/kb)
# and cuts each file into smaller pieces called "chunks".
#
# Our rule is simple: one chunk = one "## " section of a document.
# We also put the document title in front of every chunk, so a chunk
# still makes sense when it is read on its own.
#
# Each chunk is stored as a dictionary like this:
# {
#     "id": "it/password_reset.md#if-your-account-is-locked",
#     "text": "Password Reset and Account Unlock > If your account is locked\n\n...",
#     "source": "it/password_reset.md",
#     "domain": "it",
#     "title": "Password Reset and Account Unlock",
#     "section": "If your account is locked",
# }

from pathlib import Path

import tiktoken


# If a section is longer than this, we cut it into smaller pieces.
# (Right now no section in our knowledge base is this long.)
MAX_CHUNK_TOKENS = 500

# Every document must use one of these values for "domain".
VALID_DOMAINS = ["general", "it", "hr", "onboarding", "payroll"]

# tiktoken counts tokens the same way OpenAI's models do.
encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    """Return how many tokens are in the text."""
    tokens = encoder.encode(text)
    return len(tokens)


def read_front_matter(file_text):
    """
    Read the metadata block at the top of a file.

    The block looks like this:
        ---
        title: VPN Setup and Troubleshooting
        domain: it
        ---

    Returns two things: a dictionary with the metadata,
    and the rest of the file (the body).
    """
    lines = file_text.splitlines()

    # The first line must be "---"
    if len(lines) == 0 or lines[0].strip() != "---":
        raise ValueError("The file does not start with a front matter block (---)")

    metadata = {}
    closing_line_number = None

    # Look at each line after the first "---" until we find the closing "---"
    for line_number in range(1, len(lines)):
        line = lines[line_number]

        if line.strip() == "---":
            closing_line_number = line_number
            break

        # A line like "domain: it" becomes metadata["domain"] = "it"
        if ":" in line:
            parts = line.split(":", 1)
            key = parts[0].strip()
            value = parts[1].strip()
            metadata[key] = value

    if closing_line_number is None:
        raise ValueError("The front matter block is never closed with ---")

    # Everything after the closing "---" is the body of the document
    body_lines = lines[closing_line_number + 1:]
    body = "\n".join(body_lines)

    return metadata, body


def split_into_sections(body):
    """
    Split the body of a document at every "## " heading.

    Returns a list of dictionaries, one per section:
        [{"heading": "...", "content": "..."}, ...]

    Text before the first "## " heading (the "# Title" line) is skipped,
    because the title is already added to every chunk.
    """
    sections = []
    current_heading = None
    current_lines = []

    for line in body.splitlines():
        if line.startswith("## "):
            # We found a new section. First save the previous one (if there is one).
            if current_heading is not None:
                content = "\n".join(current_lines).strip()
                sections.append({"heading": current_heading, "content": content})

            # Start the new section
            current_heading = line[3:].strip()
            current_lines = []
        else:
            # Only collect lines once we are inside a section
            if current_heading is not None:
                current_lines.append(line)

    # Don't forget the last section in the file
    if current_heading is not None:
        content = "\n".join(current_lines).strip()
        sections.append({"heading": current_heading, "content": content})

    return sections


def split_long_text(text, max_tokens):
    """
    Cut text that is too long into smaller pieces.

    We only cut between paragraphs (at blank lines), never in the middle
    of a sentence. Each piece has at most max_tokens tokens
    (unless a single paragraph is longer than that on its own).
    """
    if count_tokens(text) <= max_tokens:
        return [text]

    paragraphs = text.split("\n\n")
    pieces = []
    current_piece = ""

    for paragraph in paragraphs:
        if current_piece == "":
            new_piece = paragraph
        else:
            new_piece = current_piece + "\n\n" + paragraph

        if current_piece != "" and count_tokens(new_piece) > max_tokens:
            # Adding this paragraph would make the piece too long,
            # so save the current piece and start a new one.
            pieces.append(current_piece)
            current_piece = paragraph
        else:
            current_piece = new_piece

    if current_piece != "":
        pieces.append(current_piece)

    return pieces


def make_slug(text):
    """
    Turn a heading into a short id-friendly string.
    Example: "If your account is locked" -> "if-your-account-is-locked"
    """
    slug = ""
    for character in text.lower():
        if character.isalnum():
            slug = slug + character
        else:
            slug = slug + "-"

    # Replace double dashes with single dashes
    while "--" in slug:
        slug = slug.replace("--", "-")

    # Remove dashes at the start and end
    slug = slug.strip("-")
    return slug


def chunk_file(file_path, kb_folder):
    """Read one Markdown file and return a list of chunks (dictionaries)."""
    file_text = file_path.read_text(encoding="utf-8")
    metadata, body = read_front_matter(file_text)

    # The source is the path inside data/kb, always with "/" (also on Windows),
    # for example "it/password_reset.md"
    source = file_path.relative_to(kb_folder).as_posix()

    title = metadata.get("title", file_path.stem)
    domain = metadata.get("domain", "")

    if domain not in VALID_DOMAINS:
        raise ValueError(source + ": unknown domain '" + domain + "'")

    chunks = []
    sections = split_into_sections(body)

    for section in sections:
        heading = section["heading"]
        header = title + " > " + heading

        # Leave room for the header (and the blank line after it) in the token limit
        space_for_content = MAX_CHUNK_TOKENS - count_tokens(header) - 5
        pieces = split_long_text(section["content"], space_for_content)

        for piece_number in range(len(pieces)):
            piece = pieces[piece_number]

            chunk_id = source + "#" + make_slug(heading)
            # Only add a number if the section had to be cut into several pieces
            if len(pieces) > 1:
                chunk_id = chunk_id + "-" + str(piece_number + 1)

            chunk = {
                "id": chunk_id,
                "text": header + "\n\n" + piece,
                "source": source,
                "domain": domain,
                "title": title,
                "section": heading,
            }
            chunks.append(chunk)

    return chunks


def load_all_chunks(kb_folder):
    """
    Chunk every Markdown file in the knowledge base folder.

    The files are sorted, so the chunks always come out in the same order.
    """
    kb_folder = Path(kb_folder)
    all_chunks = []

    markdown_files = sorted(kb_folder.rglob("*.md"))
    for file_path in markdown_files:
        file_chunks = chunk_file(file_path, kb_folder)
        all_chunks.extend(file_chunks)

    return all_chunks
