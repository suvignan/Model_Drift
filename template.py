"""Create the package skeleton. Never overwrites a file that already exists."""
from pathlib import Path

FILES = [
    "src/drift/__init__.py",
    "src/drift/metrics/__init__.py",
    "src/drift/metrics/psi.py",
    "src/drift/metrics/distances.py",
    "src/drift/metrics/nulls.py",
    "src/drift/metrics/thresholds.py",
    "src/drift/metrics/performance.py",
    "src/drift/profiles/__init__.py",
    "src/drift/profiles/profile.py",
    "src/drift/spec/__init__.py",
    "src/drift/spec/loader.py",
    "src/drift/adapters/__init__.py",
    "src/drift/adapters/base.py",
    "src/drift/adapters/fraud.py",
    "src/drift/adapters/tickets.py",
    "src/drift/adapters/recsys.py",
    "src/drift/components/__init__.py",
    "src/drift/entity/__init__.py",
    "src/drift/constants/__init__.py",
    "src/drift/logger/__init__.py",
    "src/drift/exception/__init__.py",
    "src/drift/utils/__init__.py",
    "tests/__init__.py",
    "tests/fixtures/.gitkeep",
    "tests/golden/.gitkeep",
    "profiles/.gitkeep",
    "scripts/compare_with_notebooks.py",
    "scripts/build_profiles.py",
]

for f in map(Path, FILES):
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        print(f"skip (exists): {f}")
    else:
        f.touch()
        print(f"created:       {f}")
