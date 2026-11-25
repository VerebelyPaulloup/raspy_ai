import argparse
import json
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "documentations" / "comparaison.md"


def load_run(path: Path):
    with open(path) as f:
        return json.load(f)


def augment_label(m, run_dir: Path):
    if "augment" in m:
        return "oui" if m["augment"] else "non"
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        return "oui" if json.loads(cfg_path.read_text()).get("AUGMENT", False) else "non"
    return "-"


def format_table(rows):
    header = ["run", "modele", "dataset", "augment", "accuracy", "f1 macro", "dice macro", "params", "temps (s)", "taille (Ko)"]
    lines = [header]
    for name, m, run_dir in rows:
        size = m.get("model_size_bytes")
        lines.append([
            name,
            m["model"],
            m["dataset"],
            augment_label(m, run_dir),
            f"{m['accuracy']:.2%}",
            f"{m['macro']['f1']:.4f}",
            f"{m['macro']['dice']:.4f}",
            str(m["n_params"]),
            f"{m['train_time_s']:.1f}",
            f"{size / 1024:.1f}" if size else "-",
        ])
    widths = [max(len(r[i]) for r in lines) for i in range(len(header))]
    out = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in lines]
    out.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        path = Path(run)
        metrics_path = path if path.suffix == ".json" else path / "metrics.json"
        rows.append((metrics_path.parent.name, load_run(metrics_path), metrics_path.parent))

    table = format_table(rows)
    print(table)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table + "\n")
    print(f"Tableau sauvegardé : {output}")


if __name__ == "__main__":
    main()
