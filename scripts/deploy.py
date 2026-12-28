"""Deploy the published image by digest and verify the running revision."""
import json
import os
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

HEALTH = "https://customer-churn-api-latest.onrender.com/health"


def deploy(hook, image, revision, model, attempts=40):
    parts = urlsplit(hook)
    if (parts.scheme != "https" or parts.netloc != "api.render.com"
            or not parts.path.startswith("/deploy/") or not parse_qs(parts.query).get("key")):
        raise SystemExit("Invalid Render deploy hook configuration")
    if not re.fullmatch(r"docker\.io/captainlevi441/customer-churn-api@sha256:[a-f0-9]{64}", image):
        raise SystemExit("Expected the published Docker Hub image digest")
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch("[0-9a-f]{64}", model):
        raise SystemExit("Missing or invalid release identity")
    try:
        request = Request(hook + "&" + urlencode({"imgURL": image}), method="POST")
        with urlopen(request, timeout=30) as response:
            if response.status not in (200, 202):
                raise SystemExit("Unexpected Render response")
    except (OSError, URLError, ValueError):
        raise SystemExit("Render rejected the hook or the request failed") from None

    for attempt in range(attempts):
        if attempt:
            time.sleep(15)
        try:
            with urlopen(HEALTH, timeout=8) as response:
                data = json.load(response)
            if (isinstance(data, dict) and data.get("status") == "healthy"
                    and data.get("revision") == revision and data.get("model_version") == model):
                print(f"Verified Render revision {revision} and model {model}")
                return
        except (OSError, URLError, ValueError):
            pass  # Cold starts and transient errors may occur during a rollout.
    raise SystemExit("Render did not serve the expected revision and model in time")


if __name__ == "__main__":
    hook = os.environ.get("RENDER_DEPLOY_HOOK_URL")
    if not hook:
        print("::warning::RENDER_DEPLOY_HOOK_URL missing. Image published, Render deployment skipped.")
    else:
        metadata = json.loads(Path("models/metadata.json").read_text())
        deploy(hook, os.environ["IMAGE_REF"], os.environ["GITHUB_SHA"], metadata["model_version"])
