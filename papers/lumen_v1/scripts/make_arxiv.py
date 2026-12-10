#!/usr/bin/env python3
"""Build papers/lumen_v1/arxiv/: flattened main.tex (all \\input inlined, all comments stripped), main.bbl,
figures actually used, then test-compile a copy in /tmp. Usage: python3 scripts/make_arxiv.py"""
import os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "arxiv")


def strip_comments(text):
    out = []
    for line in text.splitlines():
        # remove an unescaped % and everything after it
        m = re.search(r"(?<!\\)%", line)
        if m:
            kept = line[: m.start()]
            if kept.strip() == "":
                continue           # whole-line comment: drop line
            line = kept + "%"      # keep the % so line-end spacing is unchanged
        out.append(line)
    return "\n".join(out) + "\n"


def flatten(path):
    text = strip_comments(open(path).read())
    # \IfFileExists{X}{\input{X}}{<warning>} -> \input{X} (the arXiv copy has every file inlined)
    text = re.sub(r"\\IfFileExists\{([^}#]+)\}\{\\input\{\1\}\}\{\\PackageWarning\{[^}]*\}\{[^}]*\}\}",
                  lambda m: "\\input{" + m.group(1) + "}", text)

    def rep(m):
        name = m.group(1)
        f = os.path.join(ROOT, name if name.endswith(".tex") else name + ".tex")
        if not os.path.exists(f):
            return m.group(0)
        return flatten(f)
    # \input{x} outside of \IfFileExists macros' definitions; leave #1-style args alone
    return re.sub(r"\\input\{([^}#]+)\}", rep, text)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "figs"))
    tex = flatten(os.path.join(ROOT, "main.tex"))
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    # inline the bibliography (.bbl) so no BibTeX run is needed on arXiv
    bblp = os.path.join(ROOT, "main.bbl")
    if os.path.exists(bblp):
        bbl = strip_comments(open(bblp).read())
        tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*", "", tex)
        tex = re.sub(r"\\bibliography\{[^}]*\}", lambda m: bbl, tex)
    # keep only the \\nv number definitions the paper uses
    used_keys = set(re.findall(r"\\nv\{([^}]+)\}", tex))
    tex = "\n".join(l for l in tex.split("\n")
                     if not (l.startswith("\\expandafter\\def\\csname nv@")
                             and re.search(r"nv@(.+?)\\endcsname", l).group(1) not in used_keys))
    open(os.path.join(OUT, "main.tex"), "w").write(tex)
    # figures referenced
    used = set(re.findall(r"figs/([A-Za-z0-9_.\-]+)", tex))
    used |= set(re.findall(r"\\figbox\{([^}]+)\}", tex))
    for f in sorted(used):
        src = os.path.join(ROOT, "figs", f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, "figs", f))
        else:
            print("MISSING figure", f)
    if not os.path.exists(os.path.join(ROOT, "main.bbl")):
        print("WARNING: no main.bbl (run tectonic with --keep-intermediates)")
    # test compile in /tmp
    tdir = "/tmp/lumen_arxiv_test"
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    shutil.copytree(OUT, tdir)
    env = dict(os.environ, TMPDIR=".tmp")
    r = subprocess.run(["tectonic", "main.tex"], cwd=tdir, env=env, capture_output=True, text=True)
    print("test compile:", "OK" if r.returncode == 0 else "FAILED")
    if r.returncode:
        print(r.stderr[-2000:])
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print(f"arxiv/ size {size/1e6:.2f} MB; comments left: {len(re.findall(r'(?<!\\\\)%[^\\n]', tex))}")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
