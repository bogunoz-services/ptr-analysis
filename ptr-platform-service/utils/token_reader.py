import base64
import json
from dataclasses import dataclass


@dataclass
class TokenUser:
    uid: str
    name: str
    avatar_url: str | None


# Odczytuje użytkownika z tokenu Firebase (JWT) z nagłówka Authorization: "Bearer <token>".
# UWAGA: podpis NIE jest weryfikowany. To tylko odczyt danych autora wyniku.
# Weryfikacja wymaga firebase-admin: firebase_admin.auth.verify_id_token(token) zwraca te same claims
class TokenReader:
    def read_user(self, authorization: str) -> TokenUser:
        token = authorization.removeprefix("Bearer ").strip()
        try:
            payload = token.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        except (IndexError, ValueError) as e:
            raise ValueError("Authorization header does not contain a JWT token") from e

        uid = claims.get("user_id") or claims.get("sub")
        if not uid:
            raise ValueError("Token has no user id")

        return TokenUser(
            uid=uid,
            name=claims.get("name") or claims.get("email") or "Unknown",
            avatar_url=claims.get("picture"),
        )
