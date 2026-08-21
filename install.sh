#!/bin/sh
# midge installer: checks the toolchain, installs Python deps, builds the
# engine, and runs a smoke test. Safe to re-run.
set -e
say() { printf '\033[1m[install]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[install]\033[0m %s\n' "$*" >&2; exit 1; }

command -v python3 >/dev/null || fail "python3 not found — install Python 3.9+"
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
say "python $PYV"

if ! command -v cc >/dev/null && ! command -v gcc >/dev/null; then
  case "$(uname -s)" in
    Darwin) fail "no C compiler — run: xcode-select --install";;
    *)      fail "no C compiler — run: sudo apt install build-essential (Debian/Ubuntu)";;
  esac
fi

if ! python3 -m pip --version >/dev/null 2>&1; then
  fail "python3 has no pip module — install it first:
           sudo apt install python3-pip     (Debian/Ubuntu)
           python3 -m ensurepip --upgrade   (other systems)"
fi
say "installing Python dependencies"
# On a PEP 668 distribution the system Python is marked externally managed.
# Installing into it anyway (--break-system-packages) can damage packages the
# OS depends on, so fall back to a project-local venv instead — the user's
# system Python is never modified without them choosing it.
if python3 -m pip install -r requirements.txt 2>/dev/null; then
  say "dependencies installed"
elif python3 -m pip install --user -r requirements.txt 2>/dev/null; then
  say "dependencies installed for this user"
else
  say "system Python is externally managed — creating a local venv in .venv"
  python3 -m venv .venv || fail "could not create .venv — install python3-venv:
           sudo apt install python3-venv    (Debian/Ubuntu)"
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt \
    || fail "pip install failed inside .venv (see above)"
  say "dependencies installed in .venv — run midge with: .venv/bin/python ./midge ..."
  say "(or activate it once per shell: source .venv/bin/activate)"
fi

say "building the engine"
make || fail "build failed (see above)"

say "smoke test"
./midged --bench | sed 's/^/[install]   /'
say "done. Next:  ./midge ui        (web interface)"
say "        or:  ./midge check openai/gpt-oss-20b"
