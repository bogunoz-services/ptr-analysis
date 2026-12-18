import os

import httpx
from api.schemas.ptr.platform_fitting_payload import PlatformFittingPayload


class PlatformUnavailable(Exception):
    pass

def save_fitting(payload: PlatformFittingPayload, authorization: str) -> None:
    try:
        resp = httpx.post(
            f"{os.environ["PLATFORM_URL"]}/api/v1/fittings/save-fitting",
            json=payload.model_dump(),
            headers={"Authorization": authorization},   # token Firebase, weryfikuje platform-service
            timeout=10.0,
        )
        resp.raise_for_status()
    except httpx.HTTPError as e:
        raise PlatformUnavailable(str(e)) from e