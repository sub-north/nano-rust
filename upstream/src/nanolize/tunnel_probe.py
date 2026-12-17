# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded anonymous HTTPS verification of an exact temporary preview route."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_DNS_BYTES = 64 * 1024
MAX_TIMEOUT = 30.0
DOH_ENDPOINT = "https://cloudflare-dns.com/dns-query"
HOST_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com")
PATH_PATTERN = re.compile(r"/preview/[0-9a-f]{32}/")
NETWORK_ERRORS = (OSError, urllib.error.URLError, http.client.HTTPException)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate(url: str, expected_sha256: str, timeout: float):
    if (
        not isinstance(url, str)
        or not url.isascii()
        or any(ord(character) <= 32 or ord(character) == 127 for character in url)
        or "?" in url
        or "#" in url
    ):
        raise ValueError("Preview URL must be ASCII HTTPS without query, fragment or whitespace")
    try:
        parsed = urllib.parse.urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError as exc:
        raise ValueError("Invalid preview URL") from exc
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or host is None
        or HOST_PATTERN.fullmatch(host) is None
        or port not in (None, 443)
        or PATH_PATTERN.fullmatch(parsed.path) is None
        or parsed.netloc not in (host, host + ":443")
    ):
        raise ValueError("Expected an HTTPS trycloudflare.com preview token route")
    if (
        not isinstance(expected_sha256, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None
    ):
        raise ValueError("expected_sha256 must be a 64-character SHA256 hexadecimal digest")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or not 0 < timeout <= MAX_TIMEOUT
    ):
        raise ValueError("timeout must be a finite number greater than zero and at most 30 seconds")
    return host, parsed.path, expected_sha256.lower()


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Public preview probe deadline expired")
    return remaining


def _read_body(response, limit: int, deadline: float) -> bytes:
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("Preview response must use identity encoding")
    lengths = response.headers.get_all("Content-Length", [])
    if len(lengths) > 1:
        raise ValueError("Multiple Content-Length response headers")
    length = None
    if lengths:
        if re.fullmatch(r"[0-9]+", lengths[0]) is None:
            raise ValueError("Invalid response Content-Length")
        length = int(lengths[0])
        if length > limit:
            raise ValueError("Preview response exceeds the byte limit")
    body = bytearray()
    read = getattr(response, "read1", response.read)
    while True:
        # read1 returns after an available transport read, rather than waiting
        # to fill an entire chunk while a peer can keep extending the timeout.
        remaining = _remaining(deadline)
        raw = getattr(getattr(response, "fp", None), "raw", None)
        transport = getattr(raw, "_sock", None)
        if transport is not None:
            transport.settimeout(remaining)
        chunk = read(min(65536, limit - len(body) + 1))
        _remaining(deadline)
        if not chunk:
            break
        body.extend(chunk)
        if len(body) > limit:
            raise ValueError("Preview response exceeds the byte limit")
    if length is not None and len(body) != length:
        raise ValueError("Incomplete preview response body")
    return bytes(body)


def _make_opener(context):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
        urllib.request.HTTPSHandler(context=context),
    )


def _request(url: str):
    return urllib.request.Request(
        url,
        headers={"Accept-Encoding": "identity", "Cache-Control": "no-cache"},
        method="GET",
    )


def _public_addresses(opener, host: str, deadline: float) -> list[str]:
    query = urllib.parse.urlencode({"name": host, "type": "A"})
    request = _request(DOH_ENDPOINT + "?" + query)
    request.add_header("Accept", "application/dns-json")
    with opener.open(request, timeout=_remaining(deadline)) as response:
        if response.status != 200:
            return []
        payload = json.loads(_read_body(response, MAX_DNS_BYTES, deadline))
    if (
        not isinstance(payload, dict)
        or type(payload.get("Status")) is not int
        or payload["Status"] != 0
    ):
        return []
    answers = payload.get("Answer", [])
    if not isinstance(answers, list):
        return []
    addresses = []
    for answer in answers:
        if (
            not isinstance(answer, dict)
            or type(answer.get("type")) is not int
            or answer["type"] != 1
        ):
            continue
        name, data = answer.get("name"), answer.get("data")
        if (
            not isinstance(name, str)
            or name.lower().rstrip(".") != host
            or not isinstance(data, str)
        ):
            continue
        try:
            address = ipaddress.IPv4Address(data)
        except ipaddress.AddressValueError:
            continue
        if (
            address.is_global
            and not address.is_multicast
            and not address.is_reserved
            and str(address) not in addresses
        ):
            addresses.append(str(address))
            if len(addresses) == 4:
                break
    return addresses


def _direct_https(host, path, address, expected, context, deadline):
    connection = http.client.HTTPSConnection(host, timeout=_remaining(deadline), context=context)
    transport = None
    try:
        transport = socket.create_connection((address, 443), timeout=_remaining(deadline))
        transport.settimeout(_remaining(deadline))
        connection.sock = context.wrap_socket(transport, server_hostname=host)
        connection.sock.settimeout(_remaining(deadline))
        connection.request(
            "GET",
            path,
            headers={
                "Host": host,
                "Accept-Encoding": "identity",
                "Cache-Control": "no-cache",
            },
        )
        connection.sock.settimeout(_remaining(deadline))
        response = connection.getresponse()
        return (
            response.status == 200
            and hashlib.sha256(_read_body(response, MAX_BODY_BYTES, deadline)).hexdigest()
            == expected
        )
    finally:
        connection.close()
        if transport is not None:
            transport.close()


def verify_public_url(url: str, expected_sha256: str, timeout: float = 3.0) -> bool:
    """Match an anonymous HTTPS response, including a bounded public-DNS fallback.

    A fallback connects only to public A records returned by Cloudflare DNS.
    The original hostname remains the TLS identity, SNI and HTTP Host header.
    Redirects, compressed/truncated responses and partial hashes never pass.
    """
    host, path, expected = _validate(url, expected_sha256, timeout)
    deadline = time.monotonic() + timeout
    try:
        context = ssl.create_default_context()
        opener = _make_opener(context)
    except OSError:
        return False
    try:
        with opener.open(_request(url), timeout=_remaining(deadline)) as response:
            return (
                response.status == 200
                and hashlib.sha256(_read_body(response, MAX_BODY_BYTES, deadline)).hexdigest()
                == expected
            )
    except urllib.error.HTTPError:
        return False  # A redirect or HTTP failure is not a DNS/network outage.
    except ValueError:
        return False
    except NETWORK_ERRORS:
        pass
    try:
        for address in _public_addresses(opener, host, deadline):
            try:
                if _direct_https(host, path, address, expected, context, deadline):
                    return True
            except (*NETWORK_ERRORS, ValueError):
                continue
    except (*NETWORK_ERRORS, ValueError, UnicodeError):
        pass
    return False
