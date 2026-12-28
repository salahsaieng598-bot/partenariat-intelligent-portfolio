"""Build verified runtime ZIP assets for the company handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterable
from zipfile import ZIP_DEFLATED, ZipFile

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "partenariat-intelligent-runtime-v1"
GITHUB_RELEASE_ASSET_LIMIT = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PackageSpec:
    """Describe one source tree and its destination inside an asset ZIP."""

    name: str
    filename: str
    source: Path
    destination: PurePosixPath
    required: bool
    description: str
    distribution_status: str
    verification_paths: tuple[str, ...]
    excluded_prefixes: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    """Parse runtime source locations supplied by the release builder."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ner", type=Path, required=True)
    parser.add_argument("--e5", type=Path, required=True)
    parser.add_argument("--nli", type=Path, required=True)
    parser.add_argument("--rag-corpus", type=Path, required=True)
    parser.add_argument("--c4", type=Path)
    parser.add_argument("--anomaly-artifact", type=Path)
    parser.add_argument("--release-date", default=datetime.now().strftime("%Y%m%d"))
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest for one file."""

    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_source_files(
    source: Path,
    excluded_prefixes: tuple[str, ...] = (),
) -> Iterable[tuple[Path, Path]]:
    """Yield source files paired with paths relative to their source root."""

    if source.is_file():
        yield source, Path(source.name)
        return
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(source)
        if relative_path.parts and any(
            relative_path.parts[0].startswith(prefix) for prefix in excluded_prefixes
        ):
            continue
        yield path, relative_path


def validate_source(spec: PackageSpec) -> None:
    """Fail early when one configured runtime source is missing or empty."""

    if not spec.source.exists():
        raise FileNotFoundError(f"Runtime source not found: {spec.source}")
    if spec.source.is_dir() and not any(spec.source.rglob("*")):
        raise ValueError(f"Runtime source directory is empty: {spec.source}")


def build_package(spec: PackageSpec, output_dir: Path) -> dict[str, object]:
    """Create one ZIP asset and return its runtime manifest entry."""

    validate_source(spec)
    archive_path = output_dir / spec.filename
    if archive_path.exists():
        archive_path.unlink()

    files = list(iter_source_files(spec.source, spec.excluded_prefixes))
    uncompressed_bytes = sum(path.stat().st_size for path, _ in files)
    package_info = {
        "schema_version": SCHEMA_VERSION,
        "name": spec.name,
        "description": spec.description,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "distribution_status": spec.distribution_status,
        "file_count": len(files),
        "uncompressed_bytes": uncompressed_bytes,
        "destination": spec.destination.as_posix(),
    }

    logger.info("Building %s from %s", archive_path.name, spec.source)
    with ZipFile(
        archive_path,
        mode="w",
        compression=ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as archive:
        for source_path, relative_path in files:
            archive_name = spec.destination.joinpath(*relative_path.parts).as_posix()
            archive.write(source_path, archive_name)
        info_name = PurePosixPath(".runtime/package-info") / f"{spec.name}.json"
        archive.writestr(info_name.as_posix(), json.dumps(package_info, indent=2))

    archive_size = archive_path.stat().st_size
    if archive_size >= GITHUB_RELEASE_ASSET_LIMIT:
        raise ValueError(
            f"{archive_path.name} is {archive_size} bytes and exceeds the 2 GiB "
            "GitHub release asset limit. Split this package before release."
        )

    archive_hash = sha256_file(archive_path)
    sidecar_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    sidecar_path.write_text(f"{archive_hash}  {archive_path.name}\n", encoding="ascii")

    return {
        "name": spec.name,
        "file": archive_path.name,
        "sha256": archive_hash,
        "required": spec.required,
        "description": spec.description,
        "distribution_status": spec.distribution_status,
        "archive_bytes": archive_size,
        "uncompressed_bytes": uncompressed_bytes,
        "file_count": len(files),
        "verification_paths": list(spec.verification_paths),
    }


def build_specs(arguments: argparse.Namespace) -> list[PackageSpec]:
    """Create package specifications from validated command-line inputs."""

    release_date = str(arguments.release_date)
    specs = [
        PackageSpec(
            name="ner-camembert-ft",
            filename=f"partenariat-runtime-ner-{release_date}.zip",
            source=arguments.ner,
            destination=PurePosixPath("services/nlp-service/models/camembert-ner-ft"),
            required=True,
            description="Final CPU NER model without training checkpoints or optimizer state.",
            distribution_status="company-internal-rights-review-required",
            verification_paths=(
                "services/nlp-service/models/camembert-ner-ft/config.json",
                "services/nlp-service/models/camembert-ner-ft/model.safetensors",
                "services/nlp-service/models/camembert-ner-ft/tokenizer.json",
            ),
            excluded_prefixes=("checkpoint-",),
        ),
        PackageSpec(
            name="e5-multilingual-base",
            filename=f"partenariat-runtime-e5-{release_date}.zip",
            source=arguments.e5,
            destination=PurePosixPath(".runtime/models/multilingual-e5-base"),
            required=True,
            description="Local intfloat/multilingual-e5-base snapshot used by RAG and Matching.",
            distribution_status="company-internal-rights-review-required",
            verification_paths=(
                ".runtime/models/multilingual-e5-base/config.json",
                ".runtime/models/multilingual-e5-base/model.safetensors",
                ".runtime/models/multilingual-e5-base/modules.json",
            ),
        ),
        PackageSpec(
            name="nli-minilm",
            filename=f"partenariat-runtime-nli-{release_date}.zip",
            source=arguments.nli,
            destination=PurePosixPath(".runtime/models/nli-MiniLM2-L6-H768"),
            required=True,
            description="Local cross-encoder NLI model for warning-oriented coherence checks.",
            distribution_status="company-internal-rights-review-required",
            verification_paths=(
                ".runtime/models/nli-MiniLM2-L6-H768/config.json",
                ".runtime/models/nli-MiniLM2-L6-H768/tokenizer.json",
            ),
            excluded_prefixes=("onnx", "openvino"),
        ),
        PackageSpec(
            name="rag-corpus",
            filename=f"partenariat-runtime-rag-corpus-{release_date}.zip",
            source=arguments.rag_corpus,
            destination=PurePosixPath("data/rag"),
            required=True,
            description="Reviewed RAG source corpus, contract samples, and generated templates.",
            distribution_status="company-internal-corpus-redistribution-review-required",
            verification_paths=(
                "data/rag/legal",
                "data/rag/contrats",
                "data/rag/templates_ebf_rfp",
            ),
        ),
    ]

    if arguments.c4:
        specs.append(
            PackageSpec(
                name="c4-experimental",
                filename=f"partenariat-runtime-c4-{release_date}.zip",
                source=arguments.c4,
                destination=PurePosixPath("data/matching/gnn/artifacts"),
                required=False,
                description="Experimental trained C4 graph-ranking artifacts.",
                distribution_status="company-internal-experimental",
                verification_paths=(
                    "data/matching/gnn/artifacts/model.pt",
                    "data/matching/gnn/artifacts/feature_space.json",
                ),
            )
        )

    if arguments.anomaly_artifact:
        specs.append(
            PackageSpec(
                name="submission-anomaly-experimental",
                filename=f"partenariat-runtime-anomaly-{release_date}.zip",
                source=arguments.anomaly_artifact,
                destination=PurePosixPath("isolation_forest_outputs"),
                required=False,
                description="Experimental shadow-only submission anomaly model.",
                distribution_status="company-internal-experimental",
                verification_paths=(
                    "isolation_forest_outputs/isolation_forest_submission_v2.pkl",
                ),
            )
        )
    return specs


def main() -> int:
    """Build every requested runtime asset and write the aggregate manifest."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = parse_args()
    output_dir = arguments.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = [build_package(spec, output_dir) for spec in build_specs(arguments)]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_date": str(arguments.release_date),
        "installation": "Place all ZIP files beside this manifest and run setup.ps1.",
        "packages": entries,
    }
    manifest_path = output_dir / "RUNTIME_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_hash = sha256_file(manifest_path)
    (output_dir / "RUNTIME_MANIFEST.json.sha256").write_text(
        f"{manifest_hash}  {manifest_path.name}\n",
        encoding="ascii",
    )
    logger.info("Runtime manifest written to %s", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
