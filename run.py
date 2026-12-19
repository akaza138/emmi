"""Convenience launcher for running the Emmi web server."""

import os
import uvicorn


if __name__ == "__main__":
    # Hosting platforms set PORT and need the server on all interfaces.
    on_host = "PORT" in os.environ
    host = os.environ.get("EMMI_HOST", "0.0.0.0" if on_host else "127.0.0.1")
    port = int(os.environ.get("PORT") or os.environ.get("EMMI_PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
