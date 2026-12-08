"""Provider-independent authentication contracts for the SCA API."""

from __future__ import annotations

import ipaddress
import inspect
from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable

from fastapi import Depends, HTTPException, Request


class Role(str, Enum):
    STUDENT = "student"
    FACULTY = "faculty"
    OPERATOR = "operator"


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    subject: str
    roles: frozenset[Role]

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("Principal subject must be a non-empty string.")
        if not isinstance(self.roles, frozenset) or any(not isinstance(role, Role) for role in self.roles):
            raise ValueError("Principal roles must be a frozenset of Role values.")


IdentityResolver = Callable[[Request], AuthenticatedPrincipal | None | Awaitable[AuthenticatedPrincipal | None]]


class LocalDevelopmentIdentityResolver:
    """Callable marker for the fixed loopback-only development identity."""

    def __call__(self, request: Request) -> AuthenticatedPrincipal | None:
        client = request.client
        if client is None:
            return None
        try:
            if not ipaddress.ip_address(client.host).is_loopback:
                return None
        except ValueError:
            return None
        return AuthenticatedPrincipal("local-development-user", frozenset({Role.STUDENT}))


local_development_identity = LocalDevelopmentIdentityResolver()


def authentication_is_configured(*, mode: str, resolver: IdentityResolver | None) -> bool:
    """Report local development auth or presence of the required injected resolver."""
    return mode == "development" or resolver is not None


def authentication_dependencies(
    *,
    mode: str,
    resolver: IdentityResolver | None,
) -> tuple[Callable, Callable[[Role], Callable]]:
    """Build app-scoped auth dependencies without trusting request identity headers."""
    if mode == "required" and isinstance(resolver, LocalDevelopmentIdentityResolver):
        raise ValueError("The local development identity cannot be used with required authentication.")
    selected_resolver = local_development_identity if mode == "development" else resolver

    async def require_principal(request: Request) -> AuthenticatedPrincipal:
        if selected_resolver is None:
            raise HTTPException(status_code=503, detail={"code": "authentication_unavailable"})
        try:
            principal = selected_resolver(request)
            if inspect.isawaitable(principal):
                principal = await principal
        except HTTPException:
            raise
        except Exception as exc:
            # Resolver failures must not silently become anonymous access.
            raise HTTPException(status_code=503, detail={"code": "authentication_unavailable"}) from exc
        if principal is None:
            raise HTTPException(status_code=401, detail={"code": "authentication_required"}, headers={"WWW-Authenticate": "Bearer"})
        if not isinstance(principal, AuthenticatedPrincipal):
            raise HTTPException(status_code=401, detail={"code": "invalid_identity"}, headers={"WWW-Authenticate": "Bearer"})
        return principal

    def require_role(role: Role) -> Callable:
        async def dependency(principal: AuthenticatedPrincipal = Depends(require_principal)) -> AuthenticatedPrincipal:
            if role not in principal.roles:
                raise HTTPException(status_code=403, detail={"code": "permission_denied"})
            return principal

        return dependency

    return require_principal, require_role
