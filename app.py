"""Root Flask WSGI / local server entry point for Stock Studio."""

from src.config import get_settings
from src.web.app import create_app

app = create_app()

if __name__ == "__main__":
    s = get_settings()
    app.run(host=s.host, port=s.port, debug=False)
