"""Portable tests for the native Studio launcher helpers."""
from __future__ import annotations

import sys

import pytest

from satscene import studio_desktop


class FakeMenu:
    def __init__(self, title, items):
        self.title = title
        self.items = items


class FakeAction:
    def __init__(self, title, function):
        self.title = title
        self.function = function


class FakeMenuApi:
    class menu:
        Menu = FakeMenu
        MenuAction = FakeAction
        MenuSeparator = staticmethod(lambda: object())


def test_native_menu_actions_dispatch_application_commands(monkeypatch):
    monkeypatch.setattr(studio_desktop.sys, "platform", "darwin")
    commands = []
    menus = studio_desktop.build_native_menu(FakeMenuApi, commands.append)

    assert [menu.title for menu in menus] == ["File", "Edit", "View", "Help"]
    actions = {
        item.title: item.function
        for menu in menus
        for item in menu.items
        if isinstance(item, FakeAction)
    }
    actions["Preferences"]()
    actions["Zoom In (⌘+)"]()
    actions["Clear Studio Cache"]()

    assert commands == ["settings", "zoom-in", "clear-cache"]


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


def test_native_studio_window_rejects_unsupported_platform(monkeypatch):
    monkeypatch.setattr(studio_desktop.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="available on macOS and Windows only"):
        studio_desktop.launch_studio_window(app=object(), webview_api=object())


def test_studio_desktop_cli_accepts_windows(monkeypatch, tmp_path):
    import satscene.webserver  # Import before simulating Windows on the macOS test host.

    launched = {}
    monkeypatch.setattr(studio_desktop.sys, "platform", "win32")
    monkeypatch.setattr(
        studio_desktop,
        "launch_studio_window",
        lambda app, **kwargs: launched.update(kwargs),
    )
    monkeypatch.chdir(tmp_path)

    studio_desktop.main([])

    assert launched["port"] == 0
