"""Start the production demo with hosting-platform port and proxy settings."""
import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run("backend.public_app:create_public_app", factory=True,
                host=os.getenv("SCA_BIND_HOST", "127.0.0.1"),
                port=int(os.getenv("PORT", "7860")), workers=1,
                access_log=False, timeout_keep_alive=5,
                forwarded_allow_ips=os.getenv("SCA_TRUSTED_PROXIES", "127.0.0.1"))
