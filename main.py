"""ASGI entry point for the Smart Campus Assistant backend.

Run with: ``uvicorn main:app --reload``.
The previous Streamlit implementation intentionally no longer runs during import;
the maintained frontend is the Vite application in ``frontend/``.
"""

from backend.app import app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
