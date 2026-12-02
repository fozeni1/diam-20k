"""Reuse one Gazebo Transport node throughout pose playback."""

import importlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys


def _native_pose_sender(service, model):
    unavailable = (ImportError, AttributeError, OSError, TypeError)
    try:
        from google.protobuf.runtime_version import VersionError
    except ImportError:
        pass
    else:
        unavailable += (VersionError,)
    for transport, messages in (("transport", "msgs"), ("transport15", "msgs12"),
                                ("transport14", "msgs11"), ("transport13", "msgs10")):
        try:
            node_type = importlib.import_module(f"gz.{transport}").Node
            pose_type = importlib.import_module(f"gz.{messages}.pose_pb2").Pose
            boolean_type = importlib.import_module(f"gz.{messages}.boolean_pb2").Boolean
        except unavailable:
            # Missing library, or generated Protobuf code unsupported by its runtime.
            continue
        node = node_type()
        break
    else:
        return None

    def send(frame):
        _, x, y, z, qx, qy, qz, qw = frame
        pose = pose_type(name=model)
        pose.position.x, pose.position.y, pose.position.z = x, y, z
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        success, reply = node.request(service, pose, pose_type, boolean_type, 2000)
        if not success or not reply.data:
            raise RuntimeError(f"Gazebo не принял положение через {service}. Проверьте запуск world.sdf.")

    return send


class _PoseProcess:
    """One helper interpreter with Homebrew's native library paths."""

    def __init__(self, process):
        self.process = process

    def __call__(self, frame):
        try:
            self.process.stdin.write(json.dumps(frame) + "\n")
            self.process.stdin.flush()
            if select.select([self.process.stdout], [], [], 4)[0]:
                line = self.process.stdout.readline().strip()
                if line == "ok":
                    return
                if line:
                    raise RuntimeError(line)
        except OSError as error:
            raise RuntimeError("Завершилась работа локального адаптера Gazebo.") from error
        raise RuntimeError("Локальный адаптер Gazebo не ответил.")

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()


def open_pose_sender(gz, model=None):
    """Return a persistent sender, or None when Gazebo Python support is unavailable."""
    from .gazebo_world import AIRCRAFT_NAME, WORLD_NAME

    model = AIRCRAFT_NAME if model is None else model
    service = f"/world/{WORLD_NAME}/set_pose"
    sender = _native_pose_sender(service, model)
    if sender is not None or sys.platform != "darwin":
        return sender

    prefix = next((path for path in Path(gz).resolve().parents if (path / "Cellar").is_dir()), None)
    if prefix is None:
        return None
    python_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    libraries = prefix / "lib"
    packages = libraries / python_dir / "site-packages"
    if not (packages / "gz").is_dir():
        return None

    env = os.environ.copy()
    for key, path in (("PYTHONPATH", packages), ("DYLD_LIBRARY_PATH", libraries)):
        env[key] = os.pathsep.join(filter(None, (str(path), env.get(key))))
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), service, model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, env=env,
        )
    except OSError:
        return None
    sender = _PoseProcess(process)
    try:
        if select.select([process.stdout], [], [], 5)[0] and process.stdout.readline().strip() == "ready":
            return sender
    except BaseException:
        sender.close()
        raise
    sender.close()
    return None


def _serve(service, model):
    send = _native_pose_sender(service, model)
    if send is None:
        return
    print("ready", flush=True)
    for line in sys.stdin:
        try:
            send(json.loads(line))
        except RuntimeError as error:
            print(error, flush=True)
        else:
            print("ok", flush=True)


if __name__ == "__main__":
    _serve(*sys.argv[1:])
