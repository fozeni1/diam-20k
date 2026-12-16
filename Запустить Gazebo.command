#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ -x build/runtime/gazebo/bin/gz ]; then
    export CMAKE_PREFIX_PATH="$(cd build/runtime/gazebo && pwd -P)"
    export GZ_IP=127.0.0.1
    simulator_python="$(command -v python3)"
    if [ -x .venv/bin/python ]; then
        simulator_python="$PWD/.venv/bin/python"
    fi
    export PATH="$PWD/build/tools/cmake/data/bin:$CMAKE_PREFIX_PATH/bin:$PATH"
    export PYTHONPATH="$PWD/src"
    export MAMBA_ROOT_PREFIX="$PWD/build/runtime/cache"
    exec build/runtime/bin/micromamba run -p "$CMAKE_PREFIX_PATH" "$simulator_python" -m diam20k.gazebo_cockpit
fi
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv && .venv/bin/python -m pip install -e '.[gazebo]' || exit 1
fi
.venv/bin/python -m diam20k.gazebo_cockpit
code=$?
if [ "$code" -ne 0 ]; then
    read -r -p "Нажмите Enter, чтобы закрыть окно."
fi
exit "$code"
