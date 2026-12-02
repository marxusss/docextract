"""Model endpoint selection and network policy, independent of extraction."""

import ipaddress
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler

from .errors import ModelError


def resolve_endpoint(config):
    endpoint = config.base_url or os.getenv(config.base_url_env)
    model = config.model or os.getenv(config.model_env)
    if not endpoint or not model:
        raise ModelError("configure both model endpoint and model ID explicitly")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ModelError("invalid model endpoint")
    host = parsed.hostname
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host.lower() == "localhost"
    if not local and not config.allow_remote:
        raise ModelError("remote model endpoint requires explicit allow_remote")
    return endpoint.rstrip("/"), model


def resolve_local_endpoint(config):
    """Loopback by default; explicitly enabled private or shared-address networks only."""
    endpoint, model = resolve_endpoint(config)
    host = urlsplit(endpoint).hostname
    if host.lower() == "localhost":
        return endpoint, model
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ModelError("local model endpoint must use a literal local IP") from exc
    networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")
    if not address.is_loopback and not any(address in ipaddress.ip_network(n) for n in networks):
        raise ModelError("local model endpoint cannot use a public IP")
    return endpoint, model


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
