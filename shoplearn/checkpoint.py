"""Save a ``Learner`` to a file and read it back.

The file is one JSON object. ``payload`` holds the learner; ``sha256`` is the digest of the
payload, so a file that was altered or only partly written is refused instead of trusted.
JSON keeps floats exactly (shortest round-trip form) and integers of any size, which the
random generator states need.
"""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.errors import ShoplearnError
from shoplearn.training import Learner, Settings

FORMAT = "shoplearn-checkpoint"
VERSION = 1


def _digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _to_payload(learner: Learner) -> dict[str, Any]:
    settings = learner.settings
    # Standard JSON has no infinity: illegal orders and a constant step size are stored as null.
    q = [
        [float(value) if legal else None for value, legal in zip(row, legal_row, strict=True)]
        for row, legal_row in zip(learner.q, learner.mask, strict=True)
    ]
    return {
        "settings": {
            "fee": settings.fee,
            "seed": settings.seed,
            "alpha": settings.alpha,
            "half_life": None if math.isinf(settings.half_life) else settings.half_life,
            "epsilon": settings.epsilon,
        },
        "days_trained": learner.days_trained,
        "q": q,
        "visits": learner.visits.tolist(),
        **learner.random_state(),
    }


def save(learner: Learner, path: Path) -> None:
    """Write the checkpoint so that ``path`` holds either the old file or the complete new one."""
    payload = _to_payload(learner)
    document = {
        "format": FORMAT,
        "version": VERSION,
        "sha256": _digest(payload),
        "payload": payload,
    }
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as handle:
            temporary = handle.name
            json.dump(document, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except (OSError, ValueError) as exc:
        raise ShoplearnError(f"cannot write {path}: {exc}") from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def load(path: Path) -> Learner:
    """Read a checkpoint.

    Raises:
        ShoplearnError: If the file is missing, unreadable, damaged or of another version.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ShoplearnError(f"checkpoint not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ShoplearnError(f"damaged checkpoint {path}: not a text file") from exc
    except OSError as exc:
        raise ShoplearnError(f"cannot read {path}: {exc.strerror}") from exc

    try:
        document = json.loads(text)
        if document["format"] != FORMAT:
            raise ShoplearnError(f"{path} is not a shoplearn checkpoint")
        if document["version"] != VERSION:
            raise ShoplearnError(
                f"{path} has checkpoint format version {document['version']!r}; "
                f"this program reads version {VERSION}"
            )
        payload = document["payload"]
        if document["sha256"] != _digest(payload):
            raise ShoplearnError(f"damaged checkpoint {path}: checksum does not match")
        return _from_payload(payload)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ShoplearnError(f"damaged checkpoint {path}: not a complete checkpoint") from exc


def _from_payload(payload: dict[str, Any]) -> Learner:
    """Rebuild the learner; any structural surprise raises one of the errors ``load`` catches."""
    saved = payload["settings"]
    half_life = saved["half_life"]
    settings = Settings(
        fee=int(saved["fee"]),
        seed=int(saved["seed"]),
        alpha=float(saved["alpha"]),
        half_life=math.inf if half_life is None else float(half_life),
        epsilon=float(saved["epsilon"]),
    )
    learner = Learner.new(settings)

    q = np.array(
        [[-np.inf if value is None else value for value in row] for row in payload["q"]],
        dtype=float,
    )
    visits = np.array(payload["visits"], dtype=np.int64)
    if q.shape != learner.q.shape or visits.shape != learner.visits.shape:
        raise ValueError("table of the wrong shape")
    if not np.isfinite(q[learner.mask]).all() or (visits < 0).any():
        raise ValueError("table with impossible values")

    learner.q, learner.visits = q, visits
    learner.days_trained = int(payload["days_trained"])
    learner.env.set_state(payload["env"])
    learner.agent_rng.bit_generator.state = payload["agent_rng"]
    if learner.env.get_state()["stock"] is None or learner.days_trained != visits.sum():
        raise ValueError("inconsistent progress counters")
    return learner
