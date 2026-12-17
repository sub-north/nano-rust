# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for strict preview URLs, complete bodies and validated DNS fallback."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import ssl
import unittest
import urllib.error
import urllib.parse
from contextlib import ExitStack
from email.message import Message
from unittest.mock import Mock, patch

from nanolize import tunnel_probe as probe

HOST = "synthetic-preview.trycloudflare.com"
PATH = "/preview/0123456789abcdef0123456789abcdef/"
URL = "https://" + HOST + PATH
BODY = b"<!doctype html><p>synthetic preview</p>"
DIGEST = hashlib.sha256(BODY).hexdigest()


class Response:
    def __init__(self, body=BODY, status=200, *, length="auto", encoding=None, on_read=None):
        self.status = status
        self.headers = Message()
        if length is not None:
            self.headers["Content-Length"] = str(len(body) if length == "auto" else length)
        if encoding is not None:
            self.headers["Content-Encoding"] = encoding
        self.stream = io.BytesIO(body)
        self.read_sizes = []
        self.on_read = on_read

    def read1(self, count):
        self.read_sizes.append(count)
        if self.on_read is not None:
            self.on_read()
        return self.stream.read(count)

    read = read1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


def dns_response(address="104.16.230.132", **overrides):
    payload = {
        "Status": 0,
        "Answer": [{"name": HOST + ".", "type": 1, "data": address}],
        **overrides,
    }
    return Response(json.dumps(payload).encode())


class TunnelProbeTests(unittest.TestCase):
    def setUp(self):
        self.opener = Mock()
        self.original_make_opener = probe._make_opener
        patcher = patch.object(probe, "_make_opener", return_value=self.opener)
        patcher.start()
        self.addCleanup(patcher.stop)

    def verify(self, **kwargs):
        return probe.verify_public_url(URL, DIGEST, **kwargs)

    def fallback(self, response=None):
        self.opener.open.side_effect = [
            urllib.error.URLError(socket.gaierror("NXDOMAIN")),
            response or dns_response(),
        ]

    def test_normal_anonymous_https_matches_complete_body(self):
        self.opener.open.return_value = Response()
        self.assertTrue(self.verify())
        request = self.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, URL)
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.get_header("Accept-encoding"), "identity")
        self.assertIsNone(request.get_header("Authorization"))
        self.opener.open.assert_called_once()

    def test_wrong_body_is_false_without_dns_fallback(self):
        self.opener.open.return_value = Response(b"different content")
        self.assertFalse(self.verify())
        self.opener.open.assert_called_once()

    def test_non_200_status_and_redirects_do_not_trigger_fallback(self):
        for status in (201, 301, 302, 307, 308, 401, 404, 500):
            with self.subTest(status=status):
                self.opener.reset_mock()
                self.opener.open.return_value = Response(status=status)
                self.assertFalse(self.verify())
                self.opener.open.assert_called_once()

    def test_http_error_redirect_is_not_followed_or_retried(self):
        self.opener.open.side_effect = urllib.error.HTTPError(
            URL, 302, "redirect", {"Location": "https://example.com/"}, None
        )
        self.assertFalse(self.verify())
        self.opener.open.assert_called_once()
        self.assertIsNone(
            probe._NoRedirect().redirect_request(
                None, None, 302, "redirect", {}, "https://example.com/"
            )
        )

    def test_untrusted_hosts_routes_and_credentials_are_rejected_before_network(self):
        invalid = [
            "http://" + HOST + PATH,
            "https://trycloudflare.com" + PATH,
            "https://evil.example" + PATH,
            "https://" + HOST + ".evil.example" + PATH,
            "https://nested." + HOST + PATH,
            "https://user:password@" + HOST + PATH,
            "https://" + HOST + ":444" + PATH,
            "https://" + HOST + ":0443" + PATH,
            "https://127.0.0.1" + PATH,
            "https://[::1]" + PATH,
            "https://" + HOST + "/",
            URL + "?secret=value",
            URL + "#fragment",
            URL + "?",
            URL + "#",
            URL.replace("/preview/", "/preview/../preview/"),
            URL.replace("/preview/", "/%70review/"),
            URL.replace("abcdef", "ABCDEF"),
            URL[:-1],
            URL + "more",
            URL + "\n",
            URL.replace("https:", "https:\n"),
            URL.replace("synthetic", "synthétic"),
        ]
        for url in invalid:
            with self.subTest(url=url), self.assertRaises(ValueError):
                probe.verify_public_url(url, DIGEST)
        self.opener.open.assert_not_called()

    def test_invalid_hashes_and_unbounded_timeouts_are_rejected(self):
        for digest in (None, "", "f" * 63, "x" * 64, DIGEST + "\n"):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                probe.verify_public_url(URL, digest)
        for timeout in (True, None, "3", 0, -1, 31, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.verify(timeout=timeout)
        self.opener.open.assert_not_called()

    def test_explicit_https_port_and_uppercase_digest_are_supported(self):
        self.opener.open.return_value = Response()
        self.assertTrue(probe.verify_public_url("https://" + HOST + ":443" + PATH, DIGEST.upper()))

    def test_dns_fallback_uses_public_address_with_original_tls_sni_and_host(self):
        self.fallback()
        context = ssl.create_default_context()
        raw, secured, connection = Mock(), Mock(), Mock()
        connection.getresponse.return_value = Response()
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(probe.ssl, "create_default_context", return_value=context)
            )
            wrapped = stack.enter_context(
                patch.object(context, "wrap_socket", return_value=secured)
            )
            connect = stack.enter_context(
                patch.object(probe.socket, "create_connection", return_value=raw)
            )
            https = stack.enter_context(
                patch.object(probe.http.client, "HTTPSConnection", return_value=connection)
            )
            self.assertTrue(self.verify())
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertEqual(connect.call_args.args[0], ("104.16.230.132", 443))
        wrapped.assert_called_once_with(raw, server_hostname=HOST)
        self.assertEqual(https.call_args.args[0], HOST)
        args, kwargs = connection.request.call_args
        self.assertEqual(args, ("GET", PATH))
        self.assertEqual(kwargs["headers"]["Host"], HOST)
        self.assertEqual(kwargs["headers"]["Accept-Encoding"], "identity")
        self.assertIsNone(kwargs["headers"].get("Authorization"))
        raw.close.assert_called_once()
        connection.close.assert_called_once()
        request = self.opener.open.call_args.args[0]
        self.assertEqual(urllib.parse.urlsplit(request.full_url).hostname, "cloudflare-dns.com")
        self.assertEqual(
            urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query),
            {"name": [HOST], "type": ["A"]},
        )
        self.assertEqual(request.get_header("Accept"), "application/dns-json")

    def test_private_reserved_multicast_and_non_ipv4_dns_answers_cannot_connect(self):
        for address in (
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.1.1",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "240.0.0.1",
            "192.0.2.1",
            "::1",
            "invalid",
        ):
            with self.subTest(address=address):
                self.fallback(dns_response(address))
                with patch.object(probe.socket, "create_connection") as connect:
                    self.assertFalse(self.verify())
                connect.assert_not_called()

    def test_dns_answer_must_name_the_original_host(self):
        self.fallback(
            dns_response(Answer=[{"name": "other.example", "type": 1, "data": "104.16.230.132"}])
        )
        with patch.object(probe, "_direct_https") as direct:
            self.assertFalse(self.verify())
        direct.assert_not_called()

    def test_malformed_dns_and_nxdomain_are_false(self):
        for response in (
            Response(b"not JSON"),
            Response(b"[]"),
            dns_response(Status=3),
            dns_response(Answer="bad"),
            dns_response(Answer=[{"name": HOST, "type": True, "data": "104.16.230.132"}]),
        ):
            with self.subTest(response=response):
                self.fallback(response)
                with patch.object(probe, "_direct_https") as direct:
                    self.assertFalse(self.verify())
                direct.assert_not_called()

    def test_dns_http_failure_does_not_connect_to_an_address(self):
        for status in (302, 403, 500):
            with self.subTest(status=status):
                self.fallback(Response(status=status))
                with patch.object(probe, "_direct_https") as direct:
                    self.assertFalse(self.verify())
                direct.assert_not_called()

    def test_provider_network_errors_return_false(self):
        self.opener.open.side_effect = urllib.error.URLError("network down")
        self.assertFalse(self.verify())

    def test_tls_certificate_failure_returns_false_and_closes_connection(self):
        self.fallback()
        context = ssl.create_default_context()
        raw, connection = Mock(), Mock()
        with (
            patch.object(probe.ssl, "create_default_context", return_value=context),
            patch.object(
                context,
                "wrap_socket",
                side_effect=ssl.SSLCertVerificationError("bad certificate"),
            ),
            patch.object(probe.socket, "create_connection", return_value=raw),
            patch.object(probe.http.client, "HTTPSConnection", return_value=connection),
        ):
            self.assertFalse(self.verify())
        connection.request.assert_not_called()
        connection.close.assert_called_once()
        raw.close.assert_called_once()

    def test_fallback_wrong_body_and_redirect_never_pass(self):
        for response in (Response(b"wrong"), Response(status=302)):
            with self.subTest(response=response):
                self.fallback()
                context = ssl.create_default_context()
                connection = Mock()
                connection.getresponse.return_value = response
                with (
                    patch.object(probe.ssl, "create_default_context", return_value=context),
                    patch.object(context, "wrap_socket", return_value=Mock()),
                    patch.object(probe.socket, "create_connection", return_value=Mock()),
                    patch.object(probe.http.client, "HTTPSConnection", return_value=connection),
                ):
                    self.assertFalse(self.verify())
                self.assertEqual(connection.request.call_count, 1)
                self.assertEqual(connection.request.call_args.args, ("GET", PATH))

    def test_oversized_content_length_is_rejected_before_body_read(self):
        response = Response(length=probe.MAX_BODY_BYTES + 1)
        self.opener.open.return_value = response
        self.assertFalse(self.verify())
        self.assertEqual(response.read_sizes, [])

    def test_streaming_body_is_bounded_even_without_content_length(self):
        response = Response(b"123456789", length=None)
        self.opener.open.return_value = response
        with patch.object(probe, "MAX_BODY_BYTES", 8):
            self.assertFalse(self.verify())
        self.assertEqual(response.read_sizes, [9])

    def test_truncated_body_cannot_pass_even_when_its_prefix_hash_matches(self):
        self.opener.open.return_value = Response(BODY, length=len(BODY) + 10)
        self.assertFalse(self.verify())

    def test_compression_and_duplicate_content_lengths_are_rejected(self):
        duplicate = Response()
        duplicate.headers["Content-Length"] = str(len(BODY))
        for response in (duplicate, Response(encoding="gzip")):
            with self.subTest(response=response):
                self.opener.open.return_value = response
                self.assertFalse(self.verify())

    def test_a_matching_body_cannot_pass_after_the_shared_deadline(self):
        clock = [0.0]

        def expire():
            clock[0] = 4.0

        self.opener.open.return_value = Response(on_read=expire)
        with patch.object(probe.time, "monotonic", side_effect=lambda: clock[0]):
            self.assertFalse(self.verify(timeout=3))
        self.opener.open.assert_called_once()

    def test_ssl_configuration_failure_returns_false(self):
        with patch.object(
            probe.ssl, "create_default_context", side_effect=OSError("CA unavailable")
        ):
            self.assertFalse(self.verify())
        self.opener.open.assert_not_called()

    def test_dns_response_is_also_bounded(self):
        self.fallback(Response(length=probe.MAX_DNS_BYTES + 1))
        with patch.object(probe, "_direct_https") as direct:
            self.assertFalse(self.verify())
        direct.assert_not_called()

    def test_empty_response_matches_only_the_empty_file_hash(self):
        self.opener.open.return_value = Response(b"")
        self.assertTrue(probe.verify_public_url(URL, hashlib.sha256(b"").hexdigest()))

    def test_opener_disables_environment_proxies_and_uses_the_validating_context(self):
        with patch.object(probe.urllib.request, "build_opener") as build:
            context = ssl.create_default_context()
            self.assertIs(self.original_make_opener(context), build.return_value)
            build.assert_called_once()
            handlers = build.call_args.args
            self.assertEqual(handlers[0].proxies, {})
            self.assertIsInstance(handlers[1], probe._NoRedirect)
            self.assertIs(handlers[2]._context, context)
            self.assertTrue(context.check_hostname)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)


if __name__ == "__main__":
    unittest.main()
