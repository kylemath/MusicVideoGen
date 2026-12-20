#!/usr/bin/env python3
"""Launch Music Video Storyboard Studio locally."""

import os
import uvicorn


if __name__ == "__main__":
    host = os.environ.get("STUDIO_HOST", "127.0.0.1")
    port = int(os.environ.get("STUDIO_PORT", "8000"))
    uvicorn.run("backend.app:app", host=host, port=port, reload=False)
