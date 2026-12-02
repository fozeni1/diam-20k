#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv && .venv/bin/python -m pip install -e '.[gazebo]' || exit 1
fi
.venv/bin/python -m diam20k.gazebo_cockpit
code=$?
if [ "$code" -ne 0 ]; then
    read -r -p "Нажмите Enter, чтобы закрыть окно."
fi
exit "$code"
