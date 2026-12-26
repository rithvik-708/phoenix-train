"""Plots and markdown tables for E1-E5 from one results directory (SPEC §5).

  uv run --group bench python bench/plot.py results/<env>/<run>

Reads whatever is there (e1_<model>.json, e2_<model>.json, e3_<model>/e3.json,
e4_<model>/e4.json, e5_<model>/e5.json), writes <dir>/plots/*.png and <dir>/results.md.
Missing experiments are skipped, so it runs on a partial sweep too.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phoenix.chaos.goodput import young_daly  # noqa: E402

PHASES = [
    "detect", "relaunch", "spawn", "import", "rendezvous", "build", "ckpt_read", "reshard",
    "data_seek", "init", "other", "first_step", "warmup",
]  # fmt: skip


def load(p: Path) -> Any:
    return json.loads(p.read_text())


def model_of(p: Path, prefix: str) -> str:
    return p.stem.removeprefix(prefix) if p.is_file() else p.name.removeprefix(prefix)


def steady(m: dict[str, Any], key: str) -> float | None:
    s = m.get(f"{key}_steady")
    return s["median"] if s else m.get(f"{key}_first")


def fmt_ms(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x / 1e3:.2f} s" if x >= 1000 else f"{x:.0f} ms"


def e1(d: Path, outd: Path, md: list[str]) -> None:
    files = sorted(d.glob("e1_*.json"))
    if not files:
        return
    runs = {model_of(f, "e1_"): load(f) for f in files}
    md.append("## E1. Checkpoint stall vs. baselines\n")
    for model, r in runs.items():
        md.append(f"### {model} ({r['params'] / 1e6:.0f}M params, W={r['world_size']})\n")
        md.append(
            "| Method | Blocking stall δ (first / steady) | Time to durable | Step-time dip "
            "| Peak host RAM | Effective GB/s (% of fio) |"
        )
        md.append("|---|---|---|---|---|---|")
        for name, m in r["methods"].items():
            gb = m.get("gbps")
            pct = f" ({m['pct_fio']:.0f}%)" if m.get("pct_fio") else ""
            dip = f"{100 * m['dip']:+.1f}%" if m.get("dip") is not None else "–"
            md.append(
                f"| {name} | {fmt_ms(m['blocking_ms_first'])} / "
                f"{fmt_ms(steady(m, 'blocking_ms'))} | {fmt_ms(steady(m, 'durable_ms'))} | "
                f"{dip} | {m.get('peak_ram_gib', 0):.1f} GiB | "
                f"{(f'{gb:.2f}' if gb else '–')}{pct} |"
            )
        md.append("")
    if len(runs) < 1:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    methods = list(next(iter(runs.values()))["methods"])
    order = sorted(runs, key=lambda k: runs[k]["params"])
    for name in methods:
        xs, ys = [], []
        for model in order:
            m = runs[model]["methods"].get(name)
            if m and steady(m, "blocking_ms"):
                xs.append(runs[model]["params"])
                ys.append(steady(m, "blocking_ms") / 1e3)
        if xs:
            ax.plot(xs, ys, marker="o", label=name, lw=2.5 if name == "phoenix" else 1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("blocking stall δ (s, steady-state median)")
    ax.set_title("E1: checkpoint stall vs. model size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outd / "e1_stall.png", dpi=150)
    plt.close(fig)


def e2(d: Path, outd: Path, md: list[str]) -> None:
    files = sorted(d.glob("e2_*.json"))
    if not files:
        return
    md.append("## E2. Ablation ladder (one switch per rung)\n")
    for f in files:
        model = model_of(f, "e2_")
        r = load(f)
        names = list(r["methods"])
        stall = [(steady(r["methods"][n], "blocking_ms") or 0) / 1e3 for n in names]
        dur = [(steady(r["methods"][n], "durable_ms") or 0) / 1e3 for n in names]
        md.append(f"### {model}\n\n| Rung | δ | Time to durable |\n|---|---|---|")
        for n, s, t in zip(names, stall, dur, strict=True):
            md.append(f"| {n} | {fmt_ms(s * 1e3)} | {fmt_ms(t * 1e3)} |")
        md.append("")
        fig, ax = plt.subplots(figsize=(7, 4))
        x = range(len(names))
        ax.bar([i - 0.2 for i in x], stall, 0.4, label="blocking stall δ")
        ax.bar([i + 0.2 for i in x], dur, 0.4, label="time to durable")
        ax.set_xticks(list(x), names, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("seconds")
        ax.set_yscale("log")
        ax.set_title(f"E2: ablation ladder ({model})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outd / f"e2_ladder_{model}.png", dpi=150)
        plt.close(fig)


def e3(d: Path, outd: Path, md: list[str]) -> None:
    files = sorted(d.glob("e3_*/e3.json"))
    if not files:
        return
    bars: list[tuple[str, dict[str, float]]] = []
    for f in files:
        model = f.parent.name.removeprefix("e3_")
        r = load(f)
        for key in ("same_w", "resharded"):
            if r[key]["n"]:
                bars.append((f"{model}\n{key}", r[key]["restart_ms_median"]))
    md.append("## E3. Restart overhead R (median ms per phase)\n")
    md.append("| Run | " + " | ".join(PHASES) + " | total |")
    md.append("|---|" + "---|" * (len(PHASES) + 1))
    for label, ph in bars:
        md.append(
            f"| {label.replace(chr(10), ' ')} | "
            + " | ".join(f"{ph.get(k, 0):.0f}" for k in PHASES)
            + f" | {sum(ph.get(k, 0) for k in PHASES):.0f} |"
        )
    md.append("")
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(bars)) + 1.5, 4.5))
    bottom = [0.0] * len(bars)
    colors = plt.get_cmap("tab20").colors
    for i, k in enumerate(PHASES):
        vals = [ph.get(k, 0) / 1e3 for _, ph in bars]
        if any(vals):
            ax.bar([b[0] for b in bars], vals, bottom=bottom, label=k, color=colors[i])
            bottom = [a + b for a, b in zip(bottom, vals, strict=True)]
    ax.set_ylabel("seconds")
    ax.set_title("E3: restart time by phase")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(outd / "e3_restart.png", dpi=150)
    plt.close(fig)


def e4(d: Path, outd: Path, md: list[str]) -> None:
    files = sorted(d.glob("e4_*/e4.json"))
    for f in files:
        model = f.parent.name.removeprefix("e4_")
        r = load(f)
        mtbf = r["args"]["mtbf_s"]
        md.append(f"## E4. Goodput under chaos ({model}, MTBF {mtbf:.0f} s configured)\n")
        md.append("| Method | T (steps) | T (s) | Goodput | Restarts | Stall s | Lost s | δ s |")
        md.append("|---|---|---|---|---|---|---|---|")
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        by_method: dict[str, list[dict[str, Any]]] = {}
        for run in r["runs"].values():
            by_method.setdefault(run["method"], []).append(run)
        for method, runs in by_method.items():
            runs.sort(key=lambda x: x["every_steps"])
            pts = [(x["interval_s"] or x["every_steps"] * x["median_step_s"], x) for x in runs]
            for t, x in pts:
                delta = (x["model"] or {}).get("delta_s")
                md.append(
                    f"| {method} | {x['every_steps']} | {t:.1f} | {x['goodput']:.3f} | "
                    f"{x['restarts']} | {x['ckpt_stall_s']:.1f} | {x['lost_s']:.1f} | "
                    f"{(f'{delta:.3f}' if delta is not None else '–')} |"
                )
            line = ax.plot([p[0] for p in pts], [p[1]["goodput"] for p in pts], "o",
                           label=f"{method} measured")[0]  # fmt: skip
            # Young/Daly from this method's measured δ and R (medians over its runs) and the
            # configured MTBF: the curve the measured points should follow.
            # MTBF as measured (window / restarts): with the shared seed every run sees the
            # same fault times, so it is the same for all T up to faults during restarts.
            deltas = [x["model"]["delta_s"] for x in runs if x.get("model")]
            rs = [x["model"]["restart_s"] for x in runs if x.get("model")]
            ms = [x["model"]["mtbf_s"] for x in runs if x.get("model")]
            if deltas and rs:
                delta, rest = sorted(deltas)[len(deltas) // 2], sorted(rs)[len(rs) // 2]
                mtbf = sorted(ms)[len(ms) // 2]
                t_opt = young_daly(delta, mtbf, rest, 1.0)["t_opt_s"]
                lo = min(min(p[0] for p in pts) / 2, t_opt / 1.5)
                hi = max(p[0] for p in pts) * 1.5
                ts = [lo * (hi / lo) ** (i / 100) for i in range(101)]
                ys = [max(0.0, young_daly(delta, mtbf, rest, t)["goodput"]) for t in ts]
                ax.plot(ts, ys, "-", color=line.get_color(), alpha=0.6,
                        label=f"{method} Young/Daly (δ={delta:.2f}s, R={rest:.0f}s, "
                        f"MTBF={mtbf:.0f}s)")  # fmt: skip
                ax.axvline(t_opt, color=line.get_color(), ls=":", alpha=0.6)
        for name, bad in (r.get("rejected") or {}).items():
            md.append(f"| {name} | rejected: failed checks {bad} | | | | | | |")
        md.append("")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("checkpoint interval T (s)")
        ax.set_ylabel("goodput")
        ax.set_title(f"E4: goodput vs. checkpoint interval ({model}); dotted: T_opt")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outd / f"e4_goodput_{model}.png", dpi=150)
        plt.close(fig)


def e5(d: Path, outd: Path, md: list[str]) -> None:
    for f in sorted(d.glob("e5_*/e5.json")):
        model = f.parent.name.removeprefix("e5_")
        r = load(f)
        a = r["args"]
        md.append(f"## E5. Elastic determinism ({model}, W={a['nproc']} → {a['nproc_resume']})\n")
        md.append(
            f"- batch-hash match: {r['batch_hash_match']}/{r['steps']}\n"
            f"- killed after step {r['killed_after_step']}, resumed from step "
            f"{r['resumed_from_step']}\n"
            f"- max |Δloss| after resume: {r['max_abs_dloss_after_resume']:.2e}\n"
        )
        steps = list(range(1, r["steps"] + 1))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, r["loss_straight"], lw=2, label=f"uninterrupted, W={a['nproc']}")
        ax.plot(steps, r["loss_resumed"], "--", lw=1.2,
                label=f"killed + resumed on W={a['nproc_resume']}")  # fmt: skip
        ax.axvline(r["killed_after_step"], color="red", ls=":", label="SIGKILL")
        if r["resumed_from_step"]:
            ax.axvline(r["resumed_from_step"], color="gray", ls=":", label="resumed from")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title(f"E5: elastic resume ({model})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outd / f"e5_elastic_{model}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    d = Path(sys.argv[1])
    outd = d / "plots"
    outd.mkdir(parents=True, exist_ok=True)
    md = [f"# Results: {d}\n"]
    env = next((load(p).get("env") for p in sorted(d.glob("e1_*.json"))), None)
    if env:
        md.append("```\n" + json.dumps(env, indent=1) + "\n```\n")
    for fn in (e1, e2, e3, e4, e5):
        fn(d, outd, md)
    (d / "results.md").write_text("\n".join(md) + "\n")
    print(f"wrote {d / 'results.md'} and {len(list(outd.glob('*.png')))} plots in {outd}")


if __name__ == "__main__":
    main()
