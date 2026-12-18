"""Weryfikacja tokenów Firebase ID (nagłówek ``Authorization: Bearer <token>``).

Konfiguracja (zmienne środowiskowe):
  FIREBASE_PROJECT_ID     wymagane, ID projektu Firebase (to samo co VITE_FIREBASE_PROJECT_ID)
  AUTH_ALLOWED_EMAILS     opcjonalne, lista adresów oddzielonych przecinkami
  AUTH_ALLOWED_DOMAINS    opcjonalne, lista domen e-mail (np. "ug.edu.pl")

Bez list dostęp ma każdy zalogowany użytkownik projektu Firebase. Z listą wymagany
jest dodatkowo zweryfikowany adres e-mail, żeby nie dało się założyć konta na cudzy adres.

Weryfikacja wg https://firebase.google.com/docs/auth/admin/verify-id-tokens#verify_id_tokens_using_a_third-party_jwt_library
(podpis RS256 kluczem Google, aud, iss, exp/iat, niepusty sub). Wystarczy ID projektu,
konto serwisowe nie jest potrzebne.
"""
import json
import logging
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth import exceptions as google_exceptions
from google.auth import jwt

logger = logging.getLogger(__name__)

_CERTS_URL = "https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com"
_CLOCK_SKEW_SECONDS = 60

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    uid: str
    email: str | None
    name: str
    avatar_url: str | None


class _GoogleCerts:
    """Klucze publiczne Google, cache'owane zgodnie z Cache-Control: max-age."""

    def __init__(self) -> None:
        self._certs: dict[str, str] = {}
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def get(self) -> dict[str, str]:
        with self._lock:
            if time.time() >= self._expires_at:
                with urllib.request.urlopen(_CERTS_URL, timeout=5) as resp:
                    self._certs = json.load(resp)
                    match = re.search(r"max-age=(\d+)", resp.headers.get("Cache-Control", ""))
                    self._expires_at = time.time() + (int(match.group(1)) if match else 3600)
            return self._certs


_certs = _GoogleCerts()


def _project_id() -> str:
    project_id = os.environ.get("FIREBASE_PROJECT_ID", "").strip()
    if not project_id:
        raise RuntimeError("FIREBASE_PROJECT_ID is not set")
    return project_id


def init_auth() -> None:
    """Wywoływane przy starcie aplikacji: brak konfiguracji ma zatrzymać serwis, a nie otworzyć API."""
    _project_id()


def _split_env(name: str) -> set[str]:
    return {v.strip().lower() for v in os.environ.get(name, "").split(",") if v.strip()}


def _is_allowed(claims: dict) -> bool:
    emails, domains = _split_env("AUTH_ALLOWED_EMAILS"), _split_env("AUTH_ALLOWED_DOMAINS")
    if not emails and not domains:
        return True
    email = (claims.get("email") or "").lower()
    if not email or claims.get("email_verified") is not True:
        return False
    return email in emails or email.rsplit("@", 1)[-1] in domains


def verify_firebase_token(token: str) -> dict:
    """Zwraca claims tokenu albo rzuca ValueError, gdy token jest nieprawidłowy."""
    project_id = _project_id()

    header = jwt.decode_header(token)
    if header.get("alg") != "RS256":
        raise ValueError("Unexpected token algorithm")

    certs = _certs.get()
    if header.get("kid") not in certs:
        raise ValueError("Unknown signing key")

    # sprawdza podpis, exp, iat oraz aud
    claims = jwt.decode(token, certs=certs, audience=project_id, clock_skew_in_seconds=_CLOCK_SKEW_SECONDS)

    if claims.get("iss") != f"https://securetoken.google.com/{project_id}":
        raise ValueError("Invalid token issuer")
    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        raise ValueError("Token has no subject")
    if claims.get("auth_time", 0) > time.time() + _CLOCK_SKEW_SECONDS:
        raise ValueError("Token auth_time is in the future")
    return claims


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> AuthenticatedUser:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    try:
        claims = verify_firebase_token(credentials.credentials)
    except OSError:
        logger.exception("Cannot fetch Google public keys")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Authentication service unavailable")
    except (ValueError, google_exceptions.GoogleAuthError):
        raise unauthorized

    if not _is_allowed(claims):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User is not allowed")

    return AuthenticatedUser(
        uid=claims["sub"],
        email=claims.get("email"),
        name=claims.get("name") or claims.get("email") or "Unknown",
        avatar_url=claims.get("picture"),
    )
