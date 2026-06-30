import os
import sys

root_dir = os.path.join(os.path.dirname(__file__), "ROMP/src/core")
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
