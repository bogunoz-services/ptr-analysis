import os

# Źródła, z których działa portal: build w Dockerze, Vite dev oraz aplikacja Tauri
# (macOS: tauri://localhost, Windows: http(s)://tauri.localhost).
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:3000,"
    "http://localhost:5173,"
    "tauri://localhost,"
    "http://tauri.localhost,"
    "https://tauri.localhost"
)


def allowed_origins() -> list[str]:
    raw = os.environ.get("CORS_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]
