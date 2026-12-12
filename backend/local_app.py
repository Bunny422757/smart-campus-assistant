"""Serve the full campus assistant on a fixed loopback origin."""
import argparse
import threading
import time
import webbrowser
from urllib.request import build_opener, ProxyHandler

from deploy.setup_windows import ROOT, STATE, configure_local

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"


def create_local_app():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    from backend.app import create_app
    from backend.config import Settings

    api = create_app(Settings(environment="production", auth_mode="required", data_first=True, allowed_origins=()),
                     identity_resolver=local_student)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=api.router.lifespan_context)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])

    @app.middleware("http")
    async def protect_loopback(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin and origin not in {URL, f"http://localhost:{PORT}"}):
            return JSONResponse({"error": {"code": "permission_denied"}}, status_code=403)
        return await call_next(request)

    app.mount("/api", api)
    app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True))
    return app


def local_student(request):
    from backend.auth import AuthenticatedPrincipal, Role

    if request.client and request.client.host == HOST:
        return AuthenticatedPrincipal("local-student", frozenset({Role.STUDENT}))
    return None


def show_browser(server):
    from urllib.error import URLError

    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not server.should_exit:
        if server.started:
            try:
                with opener.open(URL + "/api/ready", timeout=2):
                    webbrowser.open(URL)
                    return
            except (URLError, OSError):
                pass
        time.sleep(0.5)
    if not server.should_exit:
        print("The index or model did not become ready. Review the console and run Setup.bat again.", flush=True)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not (STATE / "ready").is_file() or not (STATE / "campus.db").is_file() or not (
            ROOT / "frontend" / "dist" / "index.html").is_file():
        parser.exit(1, "Run Setup.bat first. The installation, frontend or index is missing.\n")
    configure_local()
    server = uvicorn.Server(uvicorn.Config(create_local_app(), host=HOST, port=PORT,
                                          proxy_headers=False, access_log=False))
    print(f"Smart Campus Assistant: {URL} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Thread(target=show_browser, args=(server,), daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
