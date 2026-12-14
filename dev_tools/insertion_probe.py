"""Staged contact experiment. Preserve the original fixed-distance default."""
from contact_advance import InsertionProbe


def make_controller(params):
    return InsertionProbe({"probe_distance_m": .30, **params})
