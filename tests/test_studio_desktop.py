"""Portable tests for the native macOS Studio launcher helpers."""
from __future__ import annotations

import sys

import pytest

from satscene import studio_desktop


def test_listener_binds_only_to_loopback_and_selects_an_available_port():
    listener = studio_desktop.create_loopback_listener(0)
    try:
        host, port = listener.getsockname()
        assert host == "127.0.0.1"
        assert port > 0
        assert listener.getsockname() == (host, port)
    finally:
        listener.close()


@pytest.mark.parametrize("port", [-1, 65536])
def test_listener_rejects_out_of_range_ports(port):
    with pytest.raises(ValueError, match="port must be"):
        studio_desktop.create_loopback_listener(port)


def test_listener_reports_port_conflicts():
    first = studio_desktop.create_loopback_listener(0)
    port = first.getsockname()[1]
    try:
        with pytest.raises(OSError):
            studio_desktop.create_loopback_listener(port)
    finally:
        first.close()


def test_studio_desktop_cli_defaults_to_an_ephemeral_port():
    args = studio_desktop.build_parser().parse_args([])
    assert args.port == 0
    assert args.width == studio_desktop.DEFAULT_WIDTH
    assert args.height == studio_desktop.DEFAULT_HEIGHT
    assert args.debug is False


def test_native_studio_window_is_mac_only(monkeypatch):
    monkeypatch.setattr(studio_desktop.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="available on macOS only"):
        studio_desktop.launch_studio_window(app=object(), webview_api=object())
