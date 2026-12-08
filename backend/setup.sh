#!/bin/bash
# Installs the local MLX runtime using uv (parallel Rust installer, ~3–5 seconds) and, when
# DOCUFIND_MODEL_CACHE is set, downloads the BidirLM-Omni MLX model (~2.6 GB at 8-bit, zero compilation).
# Lines starting with "::docufind" report progress to the app:
#   ::docufind runtime <fraction> <message>
#   ::docufind model <received bytes> <total bytes>
set -euo pipefail
backend_dir="$(cd "$(dirname "$0")" && pwd)"
venv_dir="${DOCUFIND_VENV_DIR:-$HOME/Library/Application Support/DocuFind/venv}"
data_dir="$(dirname "$venv_dir")"
python_command="${DOCUFIND_PYTHON:-}"
model_cache="${DOCUFIND_MODEL_CACHE:-}"
step() { echo "::docufind runtime $1 $2"; }

# Runtime packages are ~100 MB; 8-bit MLX model is ~2.6 GB (no double-size Core ML compilation!).
needed_gb=1
if [[ -n "$model_cache" ]] && [[ ! -f "$model_cache/mlx/config.json" ]]; then
  needed_gb=4
fi
mkdir -p "$data_dir"
free_kb="$(df -Pk "$data_dir" | awk 'NR == 2 { print $4 }')"
if (( free_kb < needed_gb * 1024 * 1024 )); then
  echo "DocuFind needs about $needed_gb GB of free space to install, and $(( free_kb / 1024 / 1024 )) GB is free. Free up some space, then try again." >&2
  exit 1
fi

# ── Find or fetch uv (single static binary, 10–50x faster than pip) ──────────
uv_bin=""
find_uv() {
  for candidate in "${DOCUFIND_UV:-}" "$data_dir/bin/uv" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv uv; do
    if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null 2>&1; then
      uv_bin="$(command -v "$candidate")"
      return 0
    fi
  done
  return 1
}

if ! find_uv; then
  step 0.05 "Fetching fast package installer (uv)…"
  mkdir -p "$data_dir/bin"
  uv_arch="$(uname -m)"
  case "$uv_arch" in
    arm64) uv_target="aarch64-apple-darwin" ;;
    x86_64) uv_target="x86_64-apple-darwin" ;;
    *) uv_target="" ;;
  esac
  if [[ -n "$uv_target" ]]; then
    uv_tmp="$(mktemp -d)"
    if curl --fail --location --silent --show-error --retry 3 --connect-timeout 10 \
      "https://github.com/astral-sh/uv/releases/latest/download/uv-${uv_target}.tar.gz" \
      -o "$uv_tmp/uv.tar.gz" 2>/dev/null; then
      tar -xzf "$uv_tmp/uv.tar.gz" -C "$uv_tmp"
      found_uv="$(find "$uv_tmp" -name uv -type f | head -n 1)"
      if [[ -n "$found_uv" ]]; then
        mv "$found_uv" "$data_dir/bin/uv"
        chmod +x "$data_dir/bin/uv"
        uv_bin="$data_dir/bin/uv"
      fi
    fi
    rm -rf "$uv_tmp"
  fi
fi

supported() { "$1" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)' >/dev/null 2>&1; }
requirements_file="$backend_dir/requirements.txt"

if [[ -n "$uv_bin" ]]; then
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$data_dir/uv-cache}"
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$data_dir/python-uv}"

  step 0.15 "Creating Python environment…"
  if [[ ! -x "$venv_dir/bin/python" ]] || ! supported "$venv_dir/bin/python"; then
    rm -rf "$venv_dir"
    if [[ -n "$python_command" ]] && supported "$python_command"; then
      "$uv_bin" venv --python "$python_command" "$venv_dir"
    else
      # uv finds a local Python 3.12/3.13 or downloads standalone CPython 3.12 in seconds.
      "$uv_bin" venv --python 3.12 "$venv_dir"
    fi
  fi

  step 0.35 "Installing MLX runtime packages…"
  "$uv_bin" pip install --python "$venv_dir/bin/python" -r "$requirements_file"
  step 1 "Runtime installed."
else
  # Fallback path if uv binary download failed (e.g. strict corporate firewall blocking GitHub)
  step 0.05 "Finding Python…"
  if [[ -n "$python_command" ]] && ! supported "$python_command"; then
    echo "Ignoring $python_command: DocuFind needs Python 3.11–3.13."
    python_command=""
  fi
  if [[ -z "$python_command" && -x "$venv_dir/bin/python" ]] && supported "$venv_dir/bin/python"; then
    python_command="$venv_dir/bin/python"
  fi
  if [[ -z "$python_command" ]]; then
    for candidate in python3.13 python3.12 python3.11 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11 /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 python3; do
      if command -v "$candidate" >/dev/null 2>&1 && supported "$candidate"; then
        python_command="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$python_command" ]]; then
    step 0.10 "Downloading Python 3.12…"
    python_command="$("$backend_dir/fetch_python.sh" "$data_dir/python")"
  fi
  step 0.20 "Creating the environment…"
  if [[ ! -x "$venv_dir/bin/python" ]]; then
    "$python_command" -m venv "$venv_dir"
  fi
  step 0.35 "Installing MLX runtime packages…"
  "$venv_dir/bin/python" -m pip install --quiet --upgrade pip
  "$venv_dir/bin/python" -m pip install -r "$requirements_file"
  step 1 "Runtime installed."
fi

echo "Backend ready: $venv_dir/bin/python"

if [[ -n "$model_cache" ]]; then
  if ! "$venv_dir/bin/python" "$backend_dir/model_download.py" "$model_cache"; then
    echo "The search model download did not complete. Check your internet connection, then try again." >&2
    exit 1
  fi
  echo "Search model ready."
else
  echo "Model weights are downloaded only when indexing/search first uses BidirLM."
fi
