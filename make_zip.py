"""Build TP_25011610.zip: the report PDF, and in a separate folder all source files and the logs of two complete runs.

    TP_25011610/
        TP_25011610_report.pdf
        source_code/          (README.md, src/, app/, experiments/, tests/, logs/, ...)

    .venv\\Scripts\\python make_zip.py

Takes the files git tracks or would track, so .env, .venv, data, workspace and other logs stay out.
Rebuild the PDF first if docs/report/report.html changed (see README).
"""
import subprocess
import zipfile
from pathlib import Path

NAME = "TP_25011610"
EXAMPLE_RUNS = ("20261213_131551", "20261213_131835")  # scripted run, GUI run with a follow-up


def main() -> None:
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, encoding="utf-8", check=True).stdout.split("\n")
    report = f"docs/report/{NAME}_report.pdf"
    # DEMO.md, SUNUM.md: the owner's presentation notes; the report PDF sits at the top, not twice
    files = [f for f in files if f and Path(f).is_file() and f not in (f"{NAME}.zip", "docs/DEMO.md", "docs/SUNUM.md", "docs/Sunum_notlari.pdf", "docs/Claude_sohbet_ozeti.md", report)]
    logs = [f"logs/{kind}_{run}.jsonl" for run in EXAMPLE_RUNS for kind in ("run", "llm_calls")]
    if any(f == ".env" for f in files):
        raise SystemExit(".env would be included; check .gitignore")
    out = Path(f"{NAME}.zip")
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(report, f"{NAME}/{NAME}_report.pdf")
        for f in files + [l for l in logs if Path(l).exists()]:
            z.write(f, f"{NAME}/source_code/{f}")
    print(out, round(out.stat().st_size / 2**20, 2), "MB")


if __name__ == "__main__":
    main()
