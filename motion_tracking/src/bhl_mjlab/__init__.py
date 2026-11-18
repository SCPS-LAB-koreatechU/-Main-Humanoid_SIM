"""SCPS Lab mjlab extensions: BHL / PANDORA robots and BeyondMimic tracking tasks."""

# Import mjlab first: its __init__ loads the `mjlab.tasks` entry points (which
# import bhl_mjlab.tasks). Doing it here avoids a circular import when a script
# imports bhl_mjlab.robots before anything else.
import mjlab as _mjlab  # noqa: F401
