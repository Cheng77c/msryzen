"""Injectable backend interfaces and real implementations for packaging."""
from __future__ import annotations

import logging
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .archive import sha256_file
from .models import BackendError, BuildSpec

logger = logging.getLogger(__name__)
_CHUNK_BYTES = 1 << 16


class PixiBackend(Protocol):
    """Interface for packing a lockfile into an offline environment directory."""

    def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
        """Populate ``dest_dir`` with offline environment files for ``lock_file``."""


class FetchBackend(Protocol):
    """Interface for downloading a direct payload URL to a local staging file."""

    def download(self, url: str, dest_file: Path) -> None:
        """Write downloaded payload bytes from ``url`` into ``dest_file``."""


class BuildBackend(Protocol):
    """Interface for compiling verified source tarballs inside an offline container."""

    def prepare_image(self, spec: BuildSpec, *, work_dir: Path) -> str:
        """Return the container image ref to run, building from ``spec.dockerfile_path`` when declared."""

    def build(
        self,
        spec: BuildSpec,
        *,
        image: str | None = None,
        src_dir: Path,
        patches_dir: Path,
        out_dir: Path,
    ) -> str:
        """Run ``spec.recipe_path`` inside ``image`` and write artifacts into ``out_dir``."""


CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


@dataclass(frozen=True, slots=True)
class PackerBackends:
    """Container holding the injected packaging backends."""

    pixi: PixiBackend
    fetch: FetchBackend
    build: BuildBackend | None = None


class SubprocessPixiBackend:
    """Real backend invoking ``pixi-pack`` against ``env/<platform>/pixi.lock``."""

    def __init__(self, *, pixi_pack_bin: str = "pixi-pack", timeout_s: float = 1800.0) -> None:
        self._bin = pixi_pack_bin
        self._timeout_s = timeout_s

    def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
        """Invoke ``pixi-pack`` to produce ``environment.tar`` inside ``dest_dir``."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        output_file = dest_dir / "environment.tar"
        cmd = [
            self._bin,
            "--platform",
            platform,
            "--output-file",
            str(output_file),
            str(lock_file),
        ]
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError(f"pixi-pack failed to run for {lock_file}: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise BackendError(f"pixi-pack exited with {proc.returncode} for {lock_file}: {detail}")
        if not output_file.is_file():
            raise BackendError(f"pixi-pack succeeded without creating {output_file.name}")


class UrllibFetchBackend:
    """Real direct-URL downloader using stdlib ``urllib.request``."""

    def __init__(self, *, timeout_s: float = 300.0) -> None:
        self._timeout_s = timeout_s

    def download(self, url: str, dest_file: Path) -> None:
        """Stream an HTTP(S) payload into ``dest_file``."""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            raise BackendError(f"refusing unsupported fetch URL scheme: {url!r}")
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "msryzen-packer/1"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp, dest_file.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=_CHUNK_BYTES)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise BackendError(f"failed to download {url}: {exc}") from exc


def _run_container_command(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_s)


class ContainerBuildBackend:
    """Real backend running a build recipe inside a pinned OCI image with ``--network none``."""

    def __init__(
        self,
        *,
        runtime_bin: str = "docker",
        timeout_s: float = 3600.0,
        runner: CommandRunner | None = None,
        which: Callable[[str], str | None] = shutil.which,
    ) -> None:
        self._runtime_bin = runtime_bin
        self._timeout_s = timeout_s
        self._runner = runner if runner is not None else _run_container_command
        self._which = which

    def _require_runtime(self) -> str:
        runtime = self._which(self._runtime_bin)
        if not runtime:
            raise BackendError(
                f"container runtime {self._runtime_bin!r} is unavailable; refusing to fall back to host build",
            )
        return runtime

    def prepare_image(self, spec: BuildSpec, *, work_dir: Path) -> str:
        """Build the declared Dockerfile (network allowed) tagged by content digest, or return pinned image."""
        if spec.dockerfile_path is None:
            return spec.image
        runtime = self._require_runtime()
        digest = spec.dockerfile_sha256 or sha256_file(spec.dockerfile_path)
        tag = f"msryzen-pack-build:sha256-{digest[:16]}"
        ctx_dir = work_dir / "docker-context"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        iid_file = work_dir / "image.iid"
        cmd = [
            runtime,
            "build",
            "-f",
            str(spec.dockerfile_path.resolve()),
            "-t",
            tag,
            "--iidfile",
            str(iid_file),
            str(ctx_dir.resolve()),
        ]
        try:
            proc = self._runner(cmd, self._timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError(f"container image build failed for {spec.dockerfile}: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise BackendError(
                f"container image build exited with {proc.returncode} for {spec.dockerfile}: {detail}",
            )
        image_id = iid_file.read_text(encoding="utf-8").strip() if iid_file.is_file() else "unknown"
        logger.info(
            "built container image tag=%s dockerfile=%s dockerfile_sha256=%s image_id=%s",
            tag,
            spec.dockerfile,
            digest,
            image_id,
        )
        return tag

    def build(
        self,
        spec: BuildSpec,
        *,
        image: str | None = None,
        src_dir: Path,
        patches_dir: Path,
        out_dir: Path,
    ) -> str:
        """Execute ``spec.recipe_path`` inside an isolated ``--network none`` container."""
        runtime = self._require_runtime()
        target_image = image if image is not None else spec.image
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            runtime,
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{src_dir.resolve()}:/src:ro",
            "-v",
            f"{patches_dir.resolve()}:/patches:ro",
            "-v",
            f"{spec.recipe_path.resolve()}:/recipe.sh:ro",
            "-v",
            f"{out_dir.resolve()}:/out",
            "-e",
            f"SRC_FILE={spec.src_file}",
            "-e",
            f"SRC_SHA256={spec.src_sha256}",
            target_image,
            "bash",
            "/recipe.sh",
        ]
        try:
            proc = self._runner(cmd, self._timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError(f"container build failed to run for {spec.recipe}: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise BackendError(f"container build exited with {proc.returncode} for {spec.recipe}: {detail}")
        return (proc.stdout or "") + (proc.stderr or "")


def default_backends() -> PackerBackends:
    """Return the real production backends (invoked only under ``--execute``)."""
    return PackerBackends(
        pixi=SubprocessPixiBackend(),
        fetch=UrllibFetchBackend(),
        build=ContainerBuildBackend(),
    )
