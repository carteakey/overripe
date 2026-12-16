"""Client factory for Google GenAI SDK supporting both Google AI Studio
and Google Cloud Vertex AI (Gemini Enterprise Agent Platform).
"""
import datetime
import os
import logging
import subprocess
from typing import Optional, Dict, Any, Tuple

from google import genai
from google.api_core import exceptions
from google.auth.credentials import Credentials as GoogleAuthCredentials
from google.genai import errors

from overripe.core.catalog import default_vertex_location


def is_vertex_client(client) -> bool:
    """Return True when `client` is configured for Vertex AI without raising on bare doubles."""
    return getattr(getattr(client, "_api_client", None), "vertexai", False) is True


class GcloudAccessTokenCredentials(GoogleAuthCredentials):
    """Lightweight Google Auth Credentials backed by `gcloud auth print-access-token`.

    Used as a fallback for Vertex AI project/batch calls when Application Default Credentials
    (ADC) are not configured on disk, while the local `gcloud` CLI is authenticated.
    """

    def __init__(self, account: Optional[str] = None):
        super().__init__()
        self._account = account

    def refresh(self, request) -> None:
        cmd = ["gcloud", "auth", "print-access-token"]
        if self._account:
            cmd.append(f"--account={self._account}")
        token = subprocess.check_output(cmd, text=True, timeout=30).strip()
        if not token:
            raise RuntimeError("`gcloud auth print-access-token` returned an empty token.")
        self.token = token
        # Tokens live 60m; refresh conservatively at 45m.
        self.expiry = datetime.datetime.utcnow() + datetime.timedelta(minutes=45)


def _adc_file_exists() -> bool:
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return os.path.exists(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])
    adc_default = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
    return os.path.exists(adc_default)


def _gcloud_available() -> bool:
    import shutil
    return shutil.which("gcloud") is not None


def _try_gcloud_credentials() -> Optional[GoogleAuthCredentials]:
    if not _gcloud_available():
        return None
    return GcloudAccessTokenCredentials(account=os.getenv("OVERRIPE_GCLOUD_ACCOUNT") or None)


def client_for_model(client: genai.Client, model_id: str) -> genai.Client:
    """Return a Vertex client pinned to the model's required location (e.g. `global` for NB3),
    or the original `client` unchanged for AI Studio / already-matching locations / test doubles."""
    if not is_vertex_client(client):
        return client
    api = getattr(client, "_api_client", None)
    cur_loc = getattr(api, "location", None)
    project = getattr(api, "project", None)
    if not isinstance(project, str) or not project:
        return client
    target_loc = default_vertex_location(model_id)
    if cur_loc == target_loc:
        return client
    # Cache per-location sibling clients on the parent client instance to reuse connections.
    cache = getattr(client, "_vertex_location_clients", None)
    if cache is None:
        cache = {}
        try:
            setattr(client, "_vertex_location_clients", cache)
        except Exception:
            pass
    if target_loc in cache:
        return cache[target_loc]
    creds = getattr(api, "_credentials", None)
    sibling = genai.Client(
        vertexai=True,
        project=project,
        location=target_loc,
        credentials=creds,
    )
    cache[target_loc] = sibling
    logging.info(f"Routing Vertex model {model_id} to location={target_loc} (project={project})")
    return sibling


def resolve_genai_config(
    use_vertexai: Optional[bool] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
    credentials_path: Optional[str] = None,
    api_key: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Resolves whether to use Google Cloud Vertex AI or Google AI Studio, along with
    project, location, credentials_path, and api_key from CLI flags, config dict,
    and environment variables.
    
    Returns:
        (use_vertexai, project, location, credentials_path, api_key)
    """
    gcp_cfg = (config or {}).get("google_cloud", {})

    # 1. Determine use_vertexai
    is_vertex = None
    if use_vertexai is not None:
        is_vertex = bool(use_vertexai)
    elif gcp_cfg.get("use_vertexai") is not None:
        is_vertex = bool(gcp_cfg.get("use_vertexai"))
    elif (config or {}).get("vertexai") is not None:
        is_vertex = bool((config or {}).get("vertexai"))
    else:
        # Check environment variables
        env_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI") or os.getenv("GOOGLE_GENAI_USE_ENTERPRISE") or os.getenv("VERTEXAI")
        if env_vertex is not None:
            is_vertex = env_vertex.lower() in ("true", "1", "yes", "t")

    # 2. Project
    resolved_project = (
        project
        or gcp_cfg.get("project")
        or (config or {}).get("project")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCLOUD_PROJECT")
        or os.getenv("PROJECT_ID")
    )

    # 3. Location
    resolved_location = (
        location
        or gcp_cfg.get("location")
        or (config or {}).get("location")
        or os.getenv("GOOGLE_CLOUD_LOCATION")
        or os.getenv("CLOUD_ML_REGION")
    )

    # 4. Credentials path
    resolved_creds_path = (
        credentials_path
        or gcp_cfg.get("credentials")
        or (config or {}).get("credentials")
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    )

    # 5. API key & fallback backend inference
    ai_studio_key = (
        api_key
        or (config or {}).get("api_key")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    # If is_vertex is still None, infer from project / creds vs AI Studio API key
    if is_vertex is None:
        if (resolved_project or resolved_creds_path) and not ai_studio_key:
            is_vertex = True
        else:
            is_vertex = False

    if is_vertex:
        resolved_api_key = (
            api_key
            or gcp_cfg.get("api_key")
            or (config or {}).get("api_key")
            or os.getenv("VERTEX_API_KEY")
            or os.getenv("GOOGLE_CLOUD_API_KEY")
            or ai_studio_key
        )
    else:
        resolved_api_key = ai_studio_key

    if is_vertex and not resolved_location:
        resolved_location = "us-central1"

    return is_vertex, resolved_project, resolved_location, resolved_creds_path, resolved_api_key


def get_genai_client(
    use_vertexai: Optional[bool] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
    credentials_path: Optional[str] = None,
    credentials: Optional[Any] = None,
    api_key: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> genai.Client:
    """Instantiates a genai.Client configured for either Google Cloud Vertex AI
    (Gemini Enterprise Agent Platform) or Gemini Developer API (Google AI Studio).

    Args:
        use_vertexai: Force Vertex AI (True) or AI Studio (False). If None, inferred.
        project: Google Cloud project ID (for Vertex AI).
        location: Google Cloud region (default "us-central1" for Vertex AI).
        credentials_path: Path to Service Account JSON file.
        credentials: An existing google.auth.credentials.Credentials object.
        api_key: Direct API key (for AI Studio or Vertex AI Express Mode).
        config: Optional configuration dictionary (e.g. from config.yaml).

    Returns:
        Configured genai.Client instance.
    """
    is_vertex, res_project, res_location, res_creds_path, res_api_key = resolve_genai_config(
        use_vertexai=use_vertexai,
        project=project,
        location=location,
        credentials_path=credentials_path,
        api_key=api_key,
        config=config,
    )

    if is_vertex:
        auth_credentials = credentials
        if not auth_credentials and res_creds_path:
            if not os.path.exists(res_creds_path):
                raise FileNotFoundError(f"Service account credentials file not found: {res_creds_path}")
            from google.oauth2 import service_account
            auth_credentials = service_account.Credentials.from_service_account_file(res_creds_path)

        if not auth_credentials and res_project and not _adc_file_exists():
            gcloud_creds = _try_gcloud_credentials()
            if gcloud_creds is not None:
                logging.info("ADC file not found; using lazy `gcloud auth print-access-token` credentials for Vertex AI.")
                auth_credentials = gcloud_creds

        logging.info(
            f"Initializing Google GenAI client with Google Cloud Vertex AI "
            f"(Gemini Enterprise Agent Platform) [project={res_project or 'auto'}, location={res_location}]"
        )
        try:
            return genai.Client(
                vertexai=True,
                project=res_project,
                location=res_location,
                credentials=auth_credentials,
                api_key=res_api_key if not auth_credentials and not res_project else None,
            )
        except Exception as e:
            logging.error(
                "Failed to initialize Vertex AI client. Ensure your Google Cloud Project ID is set "
                "(GOOGLE_CLOUD_PROJECT or --project) and Application Default Credentials are configured "
                "(gcloud auth application-default login or GOOGLE_APPLICATION_CREDENTIALS)."
            )
            raise e

    # AI Studio / Gemini Developer API path
    if not res_api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable not set and no Google Cloud Vertex AI configuration provided.\n"
            "- For Google AI Studio: set GEMINI_API_KEY in .env or your shell.\n"
            "- For Google Cloud ($300 free trial / Vertex AI): set GOOGLE_GENAI_USE_VERTEXAI=true and "
            "GOOGLE_CLOUD_PROJECT=<project_id> in .env (or run with --vertexai --project <id>)."
        )

    logging.info("Initializing Google GenAI client with Gemini Developer API (Google AI Studio)")
    return genai.Client(api_key=res_api_key)
