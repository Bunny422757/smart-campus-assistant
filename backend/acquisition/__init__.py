"""Bounded discovery and explicit promotion for official campus sources."""

def managed_path(relative):
    parts = relative.replace("\\", "/").casefold().split("/")
    return parts[0] == "_acquisition" or len(parts) > 1 and parts[1] == "official"
