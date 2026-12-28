# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Shared subprocess environment helper for Python tests.

The sanitizer quality gate runs CTests with LD_PRELOAD/ASAN_OPTIONS/
LSAN_OPTIONS/UBSAN_OPTIONS in the environment. Children spawned by Python
tests (host compilers, readelf, helper scripts) are not instrumented the same
way, so their process-lifetime allocations show up as LeakSanitizer reports
owned by the child runtime (e.g. cc1). Strip the sanitizer variables before
spawning any child process from a Python test.
"""

import os

SANITIZER_ENV_VARS = (
    "LD_PRELOAD",
    "ASAN_OPTIONS",
    "LSAN_OPTIONS",
    "UBSAN_OPTIONS",
    "TSAN_OPTIONS",
)


def clean_env(base=None):
    """Return a copy of the environment without sanitizer variables."""
    env = dict(os.environ if base is None else base)
    for name in SANITIZER_ENV_VARS:
        env.pop(name, None)
    return env
