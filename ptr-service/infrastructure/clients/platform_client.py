import os

import httpx
from api.schemas.ptr.platform_fitting_payload import PlatformFittingPayload


class PlatformUnavailable(Exception):
    pass


class PlatformUnauthorized(Exception):
    """Platforma odrzuciła token (401) albo użytkownik nie ma dostępu (403)."""

    def __init__(self, status_code: int):
        super().__init__(status_code)
        self.status_code = status_code

def save_fitting(payload: PlatformFittingPayload, authorization: str) -> None:
    try:
        resp = httpx.post(
            f"{os.environ["PLATFORM_URL"]}/api/v1/fittings/save-fitting",
            json=payload.model_dump(),
            headers={"Authorization": authorization},   # token Firebase, weryfikuje platform-service
            timeout=10.0,
        )
    except httpx.HTTPError as e:
        raise PlatformUnavailable(str(e)) from e

    if resp.status_code in (401, 403):
        raise PlatformUnauthorized(resp.status_code)
    try:
        resp.raise_for_status()
    except httpx.HTTPError as e:
        raise PlatformUnavailable(str(e)) from e