import os
import sys

# Make `import src...` work when pytest is run from the repository root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
