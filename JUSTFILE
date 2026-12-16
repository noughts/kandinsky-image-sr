export UV_NO_SYNC := "1"

# Create .venv and install the package with dev tools.
# Extras are positional, e.g.: just setup gguf convrot
setup *EXTRAS:
    @uv venv --allow-existing --quiet
    @{{just_executable()}} install .venv/bin/python {{EXTRAS}}

# Install into the ACTIVE conda environment instead of .venv (no venv is created).
setup-conda *EXTRAS:
    @if [ -z "${CONDA_PREFIX:-}" ]; then echo "Error: no conda environment is active. Activate one first (e.g. 'conda activate myenv')." && exit 1; fi
    @echo "=== Installing kandinsky_image_sr into conda env $CONDA_PREFIX ==="
    @{{just_executable()}} install "$CONDA_PREFIX/bin/python" {{EXTRAS}}

[private]
install python *EXTRAS:
    #!/usr/bin/env bash
    set -euo pipefail
    spec="."
    if [[ -n "{{EXTRAS}}" ]]; then
        spec=".[{{replace(EXTRAS, ' ', ',')}}]"
    fi
    uv pip install --python "{{python}}" -e "$spec" --group dev

lint:
    @uv run ruff check .
    @uv run ruff format --check .

fmt:
    @uv run ruff format .
    @uv run ruff check --fix .

test *ARGS:
    @uv run pytest {{ARGS}}

# Remove generated Python, test, lint, and package-build artifacts.
clean:
    #!/usr/bin/env bash
    set -euo pipefail
    find . -path ./.venv -prune -o -type d \( -name '__pycache__' -o -name '.ruff_cache' -o -name '.pytest_cache' -o -name 'build' -o -name 'dist' -o -name '*.egg-info' \) -prune -exec rm -rf {} +
    find . -path ./.venv -prune -o -type f \( -name '*.pyc' -o -name '*.pyo' -o -name '.coverage' -o -name '.coverage.*' \) -delete
