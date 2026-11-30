#!/usr/bin/env python3
"""Make a deterministic source archive of exactly the prospective Git upload."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

from verify_handoff import candidate_files, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("dist/github-upload.tar.gz"))
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    checked = check(root)
    if checked["errors"]:
        raise SystemExit(json.dumps(checked, indent=2))
    paths = candidate_files(root)
    if output in paths:
        raise SystemExit("Archive output must be outside the upload set; use ignored dist/")
    output.parent.mkdir(parents=True, exist_ok=True)
    members = []
    with output.open("wb") as handle, gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for path in paths:
                relative = str(path.relative_to(root))
                if path.is_symlink():
                    raise SystemExit(f"Source archive does not accept symlinks: {relative}")
                data = path.read_bytes()
                info = tarfile.TarInfo(relative)
                info.size = len(data)
                info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                info.mtime = 0
                archive.addfile(info, io.BytesIO(data))
                members.append({"path": relative, "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"archive": output.name, "bytes": output.stat().st_size,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "files": members, "file_count": len(members),
                "note": "Upload the extracted source files via Git to preserve browsable docs. No .git history, ignored artifacts, caches, or model weights included."}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
