"""Kit startup options shared by PACE simulations."""


def pace_kit_args(user_args=""):
    """Static sweep assets need no live reload. Respect explicit Kit overrides."""
    # When Linux inotify instances are exhausted, OmniClient can abort while
    # the RTX viewport registers MDL watches, before the robot is even loaded.
    defaults = ("--/app/material/disableMdlReload=true", "--/app/extensions/fsWatcherEnabled=false")
    supplied = {arg.partition("=")[0] for arg in user_args.split()}
    missing = [arg for arg in defaults if arg.partition("=")[0] not in supplied]
    return " ".join([*missing, user_args]).strip()
