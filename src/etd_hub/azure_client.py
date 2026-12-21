"""Azure OpenAI connection and deployment helpers.

The API key lives in `.env` (gitignored) and is loaded with python-dotenv —
never hardcode credentials. The client created here is shared by every LLM
call: the eval grid, the LLM-as-judge and the fine-tuning API.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, NotFoundError, OpenAI

from .config import DEPLOYMENT_ALIASES, ENV_PATH


def connect_client(env_path: Path = ENV_PATH) -> tuple[OpenAI, str]:
    """Create the Azure OpenAI client from the .env credentials.

    Args:
        env_path: Path to the gitignored .env file holding AZURE_OPENAI_ENDPOINT,
            AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT.

    Returns:
        (client, deployment_name) — the client shared by every LLM call, and
        the default chat deployment name.
    """
    load_dotenv(env_path)
    client = OpenAI(
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
    )
    deployment_name = os.environ["AZURE_OPENAI_DEPLOYMENT"]
    print(f"Connected to {os.environ['AZURE_OPENAI_ENDPOINT']} | deployment: {deployment_name}")
    return client, deployment_name


def smoke_test_chat(client: OpenAI, deployment_name: str) -> None:
    """Send a one-shot chat completion to verify the endpoint serves the deployment."""
    completion = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France?",
            }
        ],
    )
    print(completion.choices[0].message)


def deployment_id(model: str) -> str:
    """Resolve a model id to its chat deployment name (override map in config)."""
    return DEPLOYMENT_ALIASES.get(model, model)


def probe_deployment(client: OpenAI, model: str) -> bool:
    """True if the endpoint serves chat completions for this model name."""
    for kwargs in ({"max_tokens": 1}, {"max_completion_tokens": 16}):
        try:
            client.chat.completions.create(model=model, messages=[{"role": "user", "content": "ping"}], **kwargs)
            return True
        except NotFoundError:
            return False
        except BadRequestError:
            continue
    return False


def check_deployments(client: OpenAI, models: list[str]) -> dict[str, bool]:
    """Probe every model for a working chat deployment and report gaps.

    Returns:
        Mapping model -> deployed. Undeployed models are skipped by `run_grid`
        with a warning until a deployment is created in Azure AI Foundry.
    """
    deployment_ok = {m: probe_deployment(client, deployment_id(m)) for m in models}
    missing = [m for m, ok in deployment_ok.items() if not ok]
    if missing:
        print(f"no chat deployment on this endpoint for {missing} —")
        print("create deployments in Azure AI Foundry to include them; run_grid skips them until then")
    else:
        print(f"all configured models deployed: {list(deployment_ok)}")
    return deployment_ok
