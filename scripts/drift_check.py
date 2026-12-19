#!/usr/bin/env python3
"""Check the organization pages against the organization itself.

The pages (profile/README.md, ROADMAP.md, README.md) restate facts that each
repository owns, and nothing ties them to a release. This script catches the
drift that can be checked mechanically:

1. every public, non-archived repository of the organization is named on the
   profile and the README, and every crate in the roadmap as well;
2. every crate (a repository whose name is published on crates.io) shows its
   crates.io version badge and its MSRV badge on the profile and in the
   roadmap, so neither number is ever typed by hand;
3. every phrase that counts the organization's crates ("the six crates",
   "all six crates", "the six crate repositories", "of these six") matches
   the number of crates;
4. every link to a file in one of the organization's repositories
   (github.com/<org>/<repo>/blob|tree/main/<path>) still resolves.

It reads only public endpoints, uses the standard library only, and exits 1
with one line per finding. Run it locally with `python scripts/drift_check.py`
(set GITHUB_TOKEN to raise the API rate limit).
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request

ORG = "mi-for-the-rust-of-us"
PAGES = ["profile/README.md", "ROADMAP.md", "README.md"]
BADGED_PAGES = ["profile/README.md", "ROADMAP.md"]
AGENT = "mi-for-the-rust-of-us-drift-check (+https://github.com/mi-for-the-rust-of-us/.github)"
NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def request(url, method="GET", github=False):
    headers = {"User-Agent": AGENT}
    token = os.environ.get("GITHUB_TOKEN")
    if github and token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, method=method, headers=headers)


def get_json(url, github=False):
    with urllib.request.urlopen(request(url, github=github), timeout=30) as r:
        return json.load(r)


def status(url, github=False):
    try:
        with urllib.request.urlopen(request(url, "HEAD", github), timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def public_repos():
    repos, page = [], 1
    while True:
        batch = get_json(f"https://api.github.com/orgs/{ORG}/repos?type=public&per_page=100&page={page}",
                         github=True)
        repos += [r["name"] for r in batch if not r["archived"] and not r["fork"] and r["name"] != ".github"]
        if len(batch) < 100:
            return sorted(repos)
        page += 1


def is_crate(name):
    # A crate of this organization: crates.io knows the name and its repository is ours.
    try:
        data = get_json(f"https://crates.io/api/v1/crates/{name}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    repo = (data["crate"].get("repository") or "").rstrip("/").lower()
    return repo == f"https://github.com/{ORG}/{name}".lower()


def main():
    text = {p: open(os.path.join(ROOT, p), encoding="utf-8").read() for p in PAGES}
    findings = []

    repos = public_repos()
    crates = [r for r in repos if is_crate(r)]
    print(f"repositories: {', '.join(repos)}")
    print(f"crates: {', '.join(crates)}")

    # 1. Every repository is named on the profile and the README; every crate
    # in the roadmap too (a repository that is not a crate, such as a research
    # note, has no place in a roadmap of crates).
    for repo in repos:
        for page in PAGES if repo in crates else ["profile/README.md", "README.md"]:
            if f"github.com/{ORG}/{repo}" not in text[page]:
                findings.append(f"{page}: does not link to {repo}")

    # 2. Version and MSRV badges for every crate.
    for crate in crates:
        for page in BADGED_PAGES:
            for kind in ("v", "msrv"):
                if f"img.shields.io/crates/{kind}/{crate}" not in text[page]:
                    findings.append(f"{page}: no crates/{kind} badge for {crate}")

    # 3. Counted phrases.
    # Only phrases that count the whole organization: "the six crates", "all
    # six crates", "the six crate repositories", "of these six". A subset ("the
    # bottom five crates") or another project's crates ("clap (four crates)")
    # is not matched.
    words = "|".join(NUMBERS)
    count = re.compile(rf"\b(?:(?:the|all)\s+({words})\s+(?:crates|crate\s+repositories)|of these\s+({words}))\b",
                       re.IGNORECASE)
    for page in PAGES:
        for m in count.finditer(text[page]):
            n = NUMBERS[(m.group(1) or m.group(2)).lower()]
            if n != len(crates):
                line = text[page].count("\n", 0, m.start()) + 1
                findings.append(f"{page}:{line}: says \"{' '.join(m.group(0).split())}\", the organization has {len(crates)} crates")

    # 4. Links into the organization's repositories.
    link = re.compile(rf"https://github\.com/{ORG}/([\w.-]+)/(?:blob|tree)/main/([^)\s#\"'>]+)")
    seen = set()
    for page in PAGES:
        for m in link.finditer(text[page]):
            repo, path = m.group(1), m.group(2)
            if (repo, path) in seen:
                continue
            seen.add((repo, path))
            if repo == ".github" and os.path.exists(os.path.join(ROOT, path)):
                continue
            code = status(f"https://api.github.com/repos/{ORG}/{repo}/contents/{path}?ref=main", github=True)
            if code != 200:
                findings.append(f"{page}: link to {repo}/{path} answers {code}")

    for f in findings:
        print(f"DRIFT {f}")
    print(f"{len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
