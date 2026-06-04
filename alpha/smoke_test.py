# Code for: "ALPHA: Active Learning with PAC-Bayesian Theory for Android Malware Detection"
#
# Copyright 2026 by Yaomengxi Han*, Yunru Wang*, Debarghya Ghoshdastidar, Johannes Kinder
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
# Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License along with this program. If not, see
# https://www.gnu.org/licenses/.
#

"""Minimal smoke checks for the extracted ALPHA core.

This script skips heavy imports when the project environment dependencies are
not installed in the current shell.
"""

import importlib.util
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _missing(modules):
    return [name for name in modules if importlib.util.find_spec(name) is None]


def main():
    from alpha.budget import split_budget

    assert split_budget(10, 0.4) == (4, 6)

    missing = _missing(["numpy", "sklearn", "scipy", "torch", "psutil", "adapt"])
    if missing:
        print("skipping heavy ALPHA core imports; missing: " + ", ".join(missing))
        return 0

    from alpha.types import Dataset
    from alpha.disagreement import Disagreement
    from alpha.oos import KDE, OOSRelabel
    from alpha.reweight import Reweight
    from alpha.selector import AlphaSelector

    assert Dataset().get_nb_examples() == 0
    assert KDE is not None
    assert OOSRelabel is not None
    assert Disagreement is not None
    assert Reweight is not None
    assert AlphaSelector is not None
    print("ALPHA core smoke imports ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
