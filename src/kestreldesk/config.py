# config.py
#
# This file loads the settings for the whole app (API keys, Jira details,
# model names) from the .env file in the project folder.
#
# Other files get the settings like this:
#
#     from kestreldesk.config import get_settings
#     settings = get_settings()
#     print(settings.jira_project_key)

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# This file is at  <project>/src/kestreldesk/config.py
# so we go up three folders to get to the project folder.
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent.parent

ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    # Tell pydantic-settings where to find the .env file.
    # extra="ignore" means: don't crash if .env has other variables too.
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Each line below matches a variable in .env.
    # Upper/lower case doesn't matter: OPENAI_API_KEY in .env fills openai_api_key here.
    #
    # Settings WITHOUT a default value are required. If one is missing from .env,
    # the app stops straight away with an error saying which one.
    #
    # SecretStr hides the value when printed (it shows **********).
    # To get the real value, call .get_secret_value()

    # OpenAI
    openai_api_key: SecretStr
    llm_model: str = "gpt-4o-mini"
    # Used only if the main model keeps failing (see agents/llm.py and rag/answerer.py)
    fallback_llm_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    # Jira Cloud
    jira_base_url: str
    jira_email: str
    jira_api_token: SecretStr
    jira_project_key: str = "IT"


# We keep the settings here after loading them the first time,
# so the .env file is only read once.
loaded_settings = None


def get_settings():
    """Load the settings from .env (only the first time) and return them."""
    global loaded_settings

    if loaded_settings is None:
        # Settings() looks empty, but pydantic-settings fills in every value
        # from .env. The editor (Pylance) can't see that and reports
        # "Arguments missing", so we tell it to ignore that one warning.
        settings = Settings()  # pyright: ignore[reportCallIssue]

        # Remove a "/" at the end of the Jira URL, so that adding
        # "/rest/api/3/..." later never gives "//rest/api/3/..."
        settings.jira_base_url = settings.jira_base_url.rstrip("/")

        loaded_settings = settings

    return loaded_settings
