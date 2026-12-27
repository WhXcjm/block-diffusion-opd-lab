"""Host settings. Reading a project file never mutates the process environment."""
import getpass
import os
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parents[2]
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}")


def environment(project=PROJECT):
    """Process variables override the optional repository-local KEY=VALUE file."""
    values = {
        "OPD_PROJECT_ROOT": "/srv/opd",
        "OPD_DOCKER_IMAGE": "",
        "OPD_CONTAINER_USER": getpass.getuser(),
        "OPD_NPU_DEVICES": ",".join(map(str, range(16))),
        "OPD_PIP_INDEX_URL": "https://pypi.org/simple",
    }
    local = Path(project) / ".env.local"
    if local.is_file():
        for number, line in enumerate(local.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.removeprefix("export ").partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
                raise ValueError(f"Invalid setting at {local}:{number}")
            if value.startswith(("'", '"')):
                if len(value) < 2 or value[-1] != value[0]:
                    raise ValueError(f"Unclosed quote at {local}:{number}")
                value = value[1:-1]
            values[key] = value
    values.update(os.environ)
    return values


def expand(value, variables):
    """Substitute only parsed string values, so environment text cannot change YAML structure."""
    if isinstance(value, dict):
        return {key: expand(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item, variables) for item in value]
    if isinstance(value, str):
        def resolve(match):
            name = match[1]
            if not variables.get(name):
                raise ValueError(f"Missing environment setting: {name}")
            return variables[name]
        return _VARIABLE.sub(resolve, value)
    return value


def npu_devices(value, count=16):
    """Preserve the host's device order while enforcing the experiment's world size."""
    entries = [part.strip() for part in value.split(",")]
    if len(entries) != count or not all(re.fullmatch(r"0|[1-9][0-9]*", part) for part in entries):
        raise ValueError(f"OPD_NPU_DEVICES must list {count} numeric device IDs")
    if len(set(entries)) != count:
        raise ValueError("OPD_NPU_DEVICES must not repeat a device")
    return entries
