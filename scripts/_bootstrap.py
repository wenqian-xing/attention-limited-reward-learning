# -*- coding: utf-8 -*-
"""Put the repository root on `sys.path` so `import alrl` works without an
install.  Import this first in every script."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
