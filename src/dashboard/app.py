"""
src/dashboard/app.py
======================
WildGuard AI — Backward-Compatible Dashboard Entrypoint.
Delegates to the modular backend server in backend/app.py.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app

if __name__ == "__main__":
    print("=" * 60)
    print("WildGuard AI — Field Detection Portal & Stream Server")
    print("Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
