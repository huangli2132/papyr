"""Pytest configuration for Papyr tests."""

import sys
from pathlib import Path

# Add project root to path so tests can import without installing
sys.path.insert(0, str(Path(__file__).parent.parent))
