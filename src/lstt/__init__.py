"""LSTT: local Q8_0 Indian-English dictation on a Windows tray app."""


def main() -> int:
    from .app import main as app_main

    return app_main()
