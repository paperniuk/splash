#!/usr/bin/env python3
"""Build the runtime-only macOS archive and its Homebrew formula."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20260825/"
    "cpython-3.13.15%2B20260825-aarch64-apple-darwin-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "149038dd0c194c25d4616d7e42a35f67f2edee96412788f74115819b6a4c8548"
# Splash's license and the notices of the third-party code it ships.
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES")
# The GitHub repository releases are published from.
REPOSITORY = "incoai/splash"
# The m1 port's release tags: 1.9.3-m1, 1.9.3-m1.1. Homebrew's version parser
# strips "-m1" as if it were a file suffix (1.9.3-m1 parses as 1, and both
# 1.9.3-m1.1 and 1.9.2-m1.1 as 1.1), so the m1 formula declares the tag
# without it: 1.9.3-m1 -> 1.9.3, 1.9.3-m1.1 -> 1.9.3.1. The URLs keep the tag.
M1_TAG = re.compile(r"(\d+\.\d+\.\d+)-m1(\.\d+)?")
ENGINE_FILES = ("splash", "splash.metallib")
# A Metal compiler that refuses the host-step kernel leaves none, and none is needed.
OPTIONAL_ENGINE_FILES = ("host-step.metallib",)
# Imports that exercise the staged runtime's native libraries and Splash's own
# entry modules, run from the runtime's directory.
SMOKE_IMPORTS = (
    "import sys; sys.path.insert(0, '.'); "
    "import tokenizers, llguidance, numpy, PIL, transformers, huggingface_hub, pypdfium2; "
    "import server.server, install.launcher"
)


def archive_name(version, macos_min):
    """The release archive's name without its suffix. It names the major macOS
    the runtime is built for (26 for 26.4), as the formula and the cask do."""
    return f"splash-{version}-arm64-macos{macos_min.split('.')[0]}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def python_distribution():
    """The pinned standalone Python, downloaded into build/release once and
    checked against PYTHON_SHA256."""
    cached = ROOT / "build/release/python-runtime.tar.gz"
    cached.parent.mkdir(parents=True, exist_ok=True)
    if not cached.exists() or digest(cached) != PYTHON_SHA256:
        with tempfile.NamedTemporaryFile(dir=cached.parent) as download:
            with urllib.request.urlopen(PYTHON_URL, timeout=60) as response:
                shutil.copyfileobj(response, download)
            download.flush()
            if digest(Path(download.name)) != PYTHON_SHA256:
                raise ValueError("Python distribution checksum mismatch")
            # Linked into place whole, so a concurrent build never reads part of it;
            # the download itself goes away with its temporary file.
            temporary = cached.with_name(f".{Path(download.name).name}")
            os.link(download.name, temporary)
            temporary.replace(cached)
    return cached


def git(*arguments):
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def stage_runtime(destination, version, checkout=None):
    """Copy into destination what git tracks of the installer and the server, so no
    stray file or token, and the built engine, and write its release.json, with checkout
    for the command line's archive."""
    tracked = git("ls-files", "-z", "--", "install", "server", *LICENSE_FILES)
    for name in tracked.split("\0")[:-1]:
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination / name)
    (destination / "engine").mkdir()
    for name in ENGINE_FILES:
        shutil.copy2(ROOT / "build" / name, destination / "engine" / name)
    for name in OPTIONAL_ENGINE_FILES:
        if (ROOT / "build" / name).exists():
            shutil.copy2(ROOT / "build" / name, destination / "engine" / name)
    (destination / "release.json").write_text(
        json.dumps({"version": version, **(checkout or {})}, indent=2) + "\n"
    )


def build_runtime(destination, version, checkout=None):
    """Build the complete runtime in destination, an empty directory, smoke-tested in
    place. It ships as it is: the runtime writes nothing into it."""
    distribution = python_distribution()
    stage_runtime(destination, version, checkout)
    with tarfile.open(distribution) as python:
        python.extractall(destination, filter="data")
    python = destination / "python/bin/python3"
    # Without the user's site-packages: pip would leave out a pin it found there.
    subprocess.run(
        [
            str(python),
            "-s",
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--no-compile",
            "-r",
            str(destination / "install/requirements.txt"),
        ],
        check=True,
    )
    # From the staged runtime, not the developer's environment, writing no bytecode.
    subprocess.run(
        [str(python), "-I", "-B", "-c", SMOKE_IMPORTS], cwd=destination, check=True
    )
    # As the launcher starts it. -s and not -I, which would ignore PYTHONPATH.
    subprocess.run(
        [str(python), "-B", "-s", "-P", "-m", "server.server", "--help"],
        cwd=destination,
        env={**os.environ, "PYTHONPATH": str(destination)},
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [str(python), "-B", "-s", str(destination / "install/launcher.py"), "--help"],
        cwd=destination,
        check=True,
    )
    # The other entries are scripts Splash never runs, whose shebangs name this stage.
    for entry in (destination / "python/bin").iterdir():
        if not re.fullmatch(r"python3(\.\d+)?", entry.name):
            entry.unlink()
    # The signed runtime writes no bytecode: all but Transformers' 45 MB of models is
    # compiled here, in a fixed hash order, unchecked as an installer's copy is retimed.
    for cache in list(destination.rglob("__pycache__")):
        shutil.rmtree(cache)
    subprocess.run(
        [
            str(python),
            "-B",
            "-s",
            "-P",
            "-m",
            "compileall",
            "-q",
            "--invalidation-mode=unchecked-hash",
            "-x/transformers/models/",
            f"-s{destination}",
            str(destination),
        ],
        env={"PYTHONHASHSEED": "0"},
        check=True,
    )


def formula_version(version, command="splash"):
    """The version the formula declares: the m1 port's tag without "-m1",
    which Homebrew's parser strips; every other command keeps its version."""
    if command != "splash-m1":
        return version
    match = M1_TAG.fullmatch(version)
    if not match:
        raise ValueError(f"not an m1 release tag: {version}")
    return match[1] + (match[2] or "")


def formula(version, url, checksum, macos_min, command="splash", repository=REPOSITORY):
    # As a Ruby double-quoted literal, so that no input becomes executable Ruby.
    def quote(text):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("#{", "\\#{")
        return '"' + escaped + '"'

    cls = "".join(part.capitalize() for part in command.split("-"))
    requirement = f"{cls}MacOSRequirement"
    name = "Splash" if command == "splash" else "Splash-M1"
    desc = "Local inference engine for Apple silicon, built around the model"
    if command == "splash-m1":
        desc += " (M1/M2 port)"
    declared = formula_version(version, command)
    version_line = (
        f'  # The release tag is {version}; Homebrew strips "-m1" as a suffix.\n'
        f"  version {quote(declared)}\n"
        if declared != version
        else ""
    )
    if command == "splash":
        completions = (
            '    zsh_completion.install_symlink libexec/"install/completions/_splash"\n'
            '    bash_completion.install_symlink libexec/"install/completions/splash.bash" => "splash"\n'
            '    fish_completion.install_symlink libexec/"install/completions/splash.fish"\n'
        )
        caveats = (
            "      Serve a model:\n"
            "        splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M\n"
        )
    else:
        # Renamed copies of the shipped completions: they register the command
        # and rename its functions and globals, so both taps' completions
        # coexist in one shell session. The identifier prefix replaces first:
        # \bsplash\b would miss _splash_completion_source, and never matches
        # inside the renamed identifiers, whose splash has no leading boundary.
        identifier = "_" + command.replace("-", "_")
        fish_prefix = "__" + command.replace("-", "_") + "_"
        completions = (
            f'    completions = libexec/"install/completions"\n'
            f'    zsh = (completions/"_splash").read\n'
            f'      .gsub("_splash", {quote(identifier)})\n'
            f"      .gsub(/\\bsplash\\b/, {quote(command)})\n"
            f'    (zsh_completion/"_{command}").write zsh\n'
            f'    bash = (completions/"splash.bash").read\n'
            f'      .gsub("_splash", {quote(identifier)})\n'
            f"      .gsub(/\\bsplash\\b/, {quote(command)})\n"
            f"    (bash_completion/{quote(command)}).write bash\n"
            f'    fish = (completions/"splash.fish").read\n'
            f'      .gsub("__splash_", {quote(fish_prefix)})\n'
            f"      .gsub(/\\bsplash\\b/, {quote(command)})\n"
            f'    (fish_completion/"{command}.fish").write fish\n'
        )
        caveats = (
            f"      Serve a model:\n"
            f"        {command} serve --model mlx-community/Qwen3.8-27B-4bit\n"
            f"\n"
            f"      Models stay in the Hugging Face cache, shared with official Splash.\n"
            f"      User data and locks live in ~/Library/Application Support/Splash;\n"
            f"      brew uninstall keeps them. Remove them manually if unwanted.\n"
            f"\n"
            f"      Installed with install-m1.sh before? Remove its command first:\n"
            f"        curl -fsSL https://github.com/{repository}/releases/latest/download/uninstall-m1.sh | sh\n"
        )

    # -s: the bundled Python reads the user's site-packages ahead of its own. It may
    # write bytecode: brew bottle deletes what the archive ships.
    return f"""class {requirement} < Requirement
  fatal true
  satisfy(build_env: false) {{ OS.mac? && MacOS.full_version >= {quote(macos_min)} }}

  def message
    {quote(f"{name} requires macOS {macos_min} or newer.")}
  end
end

class {cls} < Formula
  desc {quote(desc)}
  homepage "https://github.com/{repository}"
  url {quote(url)}
{version_line}  sha256 {quote(checksum)}
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :tahoe
  depends_on {requirement}

  # llguidance's library has no room in its header for a longer name.
  preserve_rpath

  def install
    libexec.install Dir["*"]
    (bin/{quote(command)}).write <<~SH
      #!/bin/sh
      exec "#{{opt_libexec}}/python/bin/python3" -s -u "#{{opt_libexec}}/install/launcher.py" "$@"
    SH
    chmod 0755, bin/{quote(command)}
{completions.rstrip(chr(10))}
  end

  def caveats
    <<~CAVEAT
{caveats.rstrip(chr(10))}
    CAVEAT
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/{command} --version")
    assert_match "serve", shell_output("#{{bin}}/{command} --help")
  end
end
"""


def file_mode(mode):
    return 0o755 if mode & 0o100 else 0o644


def archive_permissions(member):
    # A shared Homebrew installation can be run by someone other than its owner.
    if member.isdir():
        member.mode = 0o755
    elif member.isfile() or member.islnk():
        member.mode = file_mode(member.mode)
    return member


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--macos-min", required=True, help="minimum macOS, e.g. 26.4")
    parser.add_argument(
        "--url", help="published tarball URL; defaults to GitHub Releases"
    )
    parser.add_argument(
        "--command", default="splash", help="command the formula installs"
    )
    parser.add_argument(
        "--repository",
        default=REPOSITORY,
        help="repository releases are published from",
    )
    parser.add_argument(
        "--formula-only",
        action="store_true",
        help="write the formula for a published archive without building one",
    )
    parser.add_argument(
        "--sha256", help="published archive's checksum; required with --formula-only"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.version):
        parser.error("invalid release version")
    try:
        formula_version(args.version, args.command)
    except ValueError as error:
        parser.error(str(error))
    dist = ROOT / "dist"
    name = archive_name(args.version, args.macos_min)
    url = (
        args.url
        or f"https://github.com/{args.repository}/releases/download/{args.version}/{name}.tar.gz"
    )
    if args.formula_only:
        if not args.sha256:
            parser.error(
                "--formula-only needs --sha256, the published archive's checksum"
            )
        dist.mkdir(exist_ok=True)
        (dist / f"{args.command}.rb").write_text(
            formula(
                args.version,
                url,
                args.sha256,
                args.macos_min,
                command=args.command,
                repository=args.repository,
            )
        )
        print(f"Wrote {dist / f'{args.command}.rb'} for the published {name}.tar.gz.")
        return
    dist.mkdir(exist_ok=True)
    archive = dist / f"{name}.tar.gz"
    if archive.exists():
        parser.error(f"release already exists: {archive}")

    # Untracked files count: the Makefile's wildcards build them.
    checkout = {
        "commit": git("rev-parse", "HEAD").strip(),
        "clean": not git("status", "--porcelain", "--untracked-files=normal"),
    }
    with tempfile.TemporaryDirectory(prefix=".package-", dir=dist) as temporary:
        stage = Path(temporary) / name
        stage.mkdir()
        build_runtime(stage, args.version, checkout)
        temporary_archive = Path(temporary) / archive.name
        with tarfile.open(temporary_archive, "w:gz") as release:
            release.add(stage, arcname=name, filter=archive_permissions)
        # An earlier release may still have a hard link to the checksum.
        # Replace both files by name so that its copies keep their bytes.
        checksum = digest(temporary_archive)
        sidecar = Path(temporary) / f"{archive.name}.sha256"
        sidecar.write_text(checksum + "\n")
        temporary_archive.replace(archive)
        sidecar.replace(dist / sidecar.name)
    (dist / f"{args.command}.rb").write_text(
        formula(
            args.version,
            url,
            checksum,
            args.macos_min,
            command=args.command,
            repository=args.repository,
        )
    )
    print(
        f"Built {archive}; run make package-bottle RELEASE_VERSION={args.version} "
        "before publishing the Homebrew formula."
    )


if __name__ == "__main__":
    main()
