#!/usr/bin/env python3
"""Close the preregistered HSSD cycles from completed, verified artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from common import JU, OUT
from render_furnished_bank import DEST, read_json

CYCLES = Path("/root/research_guide/cycles")
REPO = JU / "av_localization"
MIRROR = REPO / "experiments/ju_geom"
BOARD = Path("/root/lab-gpu-board")
KST = timezone(timedelta(hours=9))
MARK = "## 관측 결과"
RESULT_SIZE_LIMIT = 5_000_000
GPU_JOBS = {"q2": "02_cycle13_seeds34", "q3": "03_scaled116_seeds23", "q4": "04_scratch40"}
CYCLE_IDS = {"q2": "1343", "q3": "1344", "q4": "1345", "cycle18": "1500", "cycle19": "1700", "cycle20": "2030",
             "cycle21b": "0000", "cycle22": "0300", "cycle23": "0530", "cycle24": "0800",
             "cycle25": "1200", "cycle26": "1210", "cycle27": "1330"}
TRAILER = "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"


def write_verified(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
    if temporary.read_bytes() != data:
        raise OSError(f"Could not verify write to {temporary}")
    temporary.chmod(0o644)
    temporary.replace(path)


def git(repo, *args, **kwargs):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, **kwargs)


def close_report(cycle, grade, headline, body, sources):
    date = "20261205" if cycle in ("cycle21b", "cycle22", "cycle23", "cycle24", "cycle25", "cycle26", "cycle27") else "20261204"
    name = f"av_localization_ju_hssd_{date}_{CYCLE_IDS[cycle]}.md"
    report = CYCLES / name
    mirror = MIRROR / "cycles" / name
    archived = [(path, MIRROR / "results" / filename) for path, filename in sources]
    for path, _ in archived:
        if path.stat().st_size > RESULT_SIZE_LIMIT:
            raise ValueError(f"Result exceeds 5 MB and must be indexed on storage: {path}")
    logs = {"cycle18": OUT / "logs/render_furnished_bank.log",
            "cycle19": OUT / "logs/furnished_bank_cycle19_waiter.log",
            "cycle20": OUT / "logs/furnished_bank_cycle20_waiter.log",
            "cycle21b": OUT / "logs/box_bank_cycle21b_waiter.log",
            "cycle22": OUT / "logs/fidelity_ladder_cycle22_waiter.log",
            "cycle23": OUT / "logs/annotation_spec_cycle23_waiter.log",
            "cycle24": OUT / "logs/placement_replication_cycle24_waiter.log",
            "cycle25": OUT / "logs/fusion_furnished_cycle25.log",
            "cycle26": OUT / "logs/furnished_encoder_cycle26_waiter.log",
            "cycle27": OUT / "logs/oracle_descriptor_cycle27.log"}
    log = logs[cycle] if cycle in logs else JU / "queue/logs" / f"{GPU_JOBS[cycle]}.log"
    src = (archived[0][1] if archived else log).relative_to(JU)
    title = f"WIN: {grade} | {headline} | src: {src}\n"
    with (Path(tempfile.gettempdir()) / "av_localization_ju-cycle-reports.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        branch = git(REPO, "branch", "--show-current", capture_output=True).stdout.strip()
        if branch != "ju/geom-acoustic":
            raise ValueError(f"Expected ju/geom-acoustic, found {branch}")
        old = report.read_text()
        if MARK not in old:
            if mirror.read_text() != old:
                raise ValueError(f"Cycle mirror differs from canonical file: {mirror}")
            _, _, prereg = old.partition("\n")
            updated = title + prereg.rstrip() + f"\n\n{MARK}\n\n" + body.strip() + "\n"
            write_verified(report, updated.encode())
        elif not old.startswith(title) or not old.endswith(body.strip() + "\n"):
            raise ValueError(f"Existing cycle result differs: {report}")
        write_verified(mirror, report.read_bytes())
        for path, destination in archived:
            write_verified(destination, path.read_bytes())
        paths = [str(path.relative_to(REPO)) for path in [mirror, *(dst for _, dst in archived)]]
        git(REPO, "add", "--", *paths)
        git(REPO, "diff", "--cached", "--check", "--", *paths)
        if git(REPO, "diff", "--cached", "--name-only", "--", *paths, capture_output=True).stdout:
            git(REPO, "-c", "user.name=Claude (ju session)", "-c", "user.email=branden.c.w.kang@gmail.com",
                "commit", "--only", "-m", f"ju_geom: report {cycle} results", "-m", TRAILER, "--", *paths)
        commit = git(REPO, "log", "-1", "--format=%H", "--", paths[0], capture_output=True).stdout.strip()
        print(f"{cycle} {commit} {report}", flush=True)


def signed(value):
    return f"{100 * value:+.2f}"


def interval(values):
    return f"[{signed(values[0])}, {signed(values[1])}]"


def paired_cycle(cycle, result, judge):
    summary = read_json(result)
    fused = read_json(judge)
    rows = summary["seeds"]
    deltas = np.array([row["acoustic_delta"] for row in rows])
    if cycle == "q2":
        pairs = [("s0_ep4", "_cycle13ps"), ("s1_ep6", "_cycle13ps"), ("s2_ep6", "_cycle13ps"),
                 ("s3_ep6", "_cycle13_seeds34"), ("s4_ep6", "_cycle13_seeds34")]
        source_by_tag = {"_cycle13ps": read_json(OUT / "lite_fused_eval_cycle13ps.json"),
                         "_cycle13_seeds34": fused}
        decision = "Go (auxiliary only)" if deltas.mean() > deltas.std(ddof=1) and summary["scene_ci_on_seed_average"][0] > 0 else "Stop"
    else:
        pairs = [("s0", "_scratch40"), ("s1", "_scratch40")]
        source_by_tag = {"_scratch40": fused}
        decision = "Go" if all(row["acoustic_delta"] >= .02 and row["scene_ci"][0] > 0 for row in rows) else "Kill"
    assert len(rows) == len(pairs) and summary["decision"] == decision
    np.testing.assert_allclose(deltas.mean(), summary["mean_acoustic_delta"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(deltas.std(ddof=1), summary["sample_seed_std"], atol=1e-12, rtol=0)
    table = ["| Seed | Control acoustic % | Twin acoustic % | Δ pt | 95% scene CI pt | Δ fused pt at control best w |",
             "|---|---:|---:|---:|---:|---:|"]
    from pairwise_lite import ci
    grids = OUT / "lite_fused_perscene"
    for (seed, tag), row in zip(pairs, rows):
        metrics = source_by_tag[tag]
        control, twin = metrics[f"control_{seed}"]["acoustic_macro"], metrics[f"twin_{seed}"]["acoustic_macro"]
        with np.load(grids / f"control_{seed}{tag}.npz") as c, np.load(grids / f"twin_{seed}{tag}.npz") as t:
            scenes = sorted(c.files)
            assert sorted(t.files) == scenes and len(scenes) == row["n_scenes"] == 19
            control_grid, twin_grid = np.array([c[s].mean(0) for s in scenes]), np.array([t[s].mean(0) for s in scenes])
        by_scene = twin_grid - control_grid
        weight = control_grid.mean(0).argmax()
        rng = np.random.default_rng(0)
        np.testing.assert_allclose([twin - control, by_scene[:, -1].mean()], row["acoustic_delta"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(ci(by_scene[:, -1], rng), row["scene_ci"], atol=1e-12, rtol=0)
        fused_delta = by_scene[:, weight]
        table.append(f"| {seed} | {100 * control:.2f} | {100 * twin:.2f} | {signed(row['acoustic_delta'])} | "
                     f"{interval(row['scene_ci'])} | {signed(fused_delta.mean())} {interval(ci(fused_delta, rng))} |")
    return summary, deltas, decision, "\n".join(table)


def close_q2():
    result, judge = OUT / "cycle13_seeds34_pairs.json", OUT / "lite_fused_eval_cycle13_seeds34.json"
    summary, deltas, decision, table = paired_cycle("q2", result, judge)
    grade = int(decision.startswith("Go"))
    verdict = "사전등록 바(+4.5) 미달; 부가 항으로만 유효" if grade else "재현 기준 미달"
    body = f"""{table}

- 배운 점은 5개 seed 평균 **{signed(deltas.mean())} pt**, 표본 SD **{100 * deltas.std(ddof=1):.2f} pt**, 양수 **{sum(deltas > 0)}/5**, seed 평균의 paired scene CI **{interval(summary['scene_ci_on_seed_average'])} pt**라는 점이다.
- 반증한 범위는 이 결과를 원래 +4.5 pt 바를 통과한 주효과로 보는 해석이다. 표의 seed 0은 ep4, 나머지는 ep6이다.
- 남은 불확실성은 fused와 다른 split으로의 전이다.
- 투자 판정은 원래 +4.5 pt 바 미달이다. 재현 결과는 부가 항의 근거로만 기록한다. Test는 승인하지 않는다."""
    close_report("q2", grade, f"Q2 twin term 5-seed {signed(deltas.mean())} pt, {verdict}",
                 body, [(result, result.name), (judge, judge.name)])


def close_q3():
    result = OUT / "lite_eval_seeds23.json"
    data = read_json(result)
    names = ("many116_ep5", "s1", "s2", "s3")
    values = np.array([data["summary"][name]["scene_macro_R1"] for name in names])
    baseline = data["parity"]["reference"]
    assert baseline == .386 and all(data["summary"][name]["scenes"] == 19 for name in names)
    mean, sd = values.mean(), values.std(ddof=1)
    np.testing.assert_allclose([mean, sd, values.min(), values.max()],
                               [data["parity"][key] for key in ("mean", "sample_std", "minimum", "maximum")])
    decision = "Go (mean parity)" if mean >= baseline else "Pivot (seed-sensitive)" if values.max() >= baseline else "Stop"
    assert data["parity"]["decision"] == decision
    grade = int(decision.startswith("Go"))
    epochs = [read_json(OUT / f"encoder_runs/scaled116_s{seed}/history.json")["best_epoch"] for seed in range(4)]
    assert epochs[0] == 5
    table = "\n".join(["| Seed | Val-3 selected epoch | Lite-19 acoustic macro % | vs 38.6 pt |", "|---|---:|---:|---:|",
                       *(f"| {seed} | {epoch} | {100 * score:.2f} | {signed(score - baseline)} |"
                         for seed, (epoch, score) in enumerate(zip(epochs, values)))])
    body = f"""{table}

- 배운 점은 4개 seed 평균 **{100 * mean:.2f}%**, 표본 SD **{100 * sd:.2f} pt**, 범위 **{100 * values.min():.2f}–{100 * values.max():.2f}%**라는 점이다. 동료 기준 38.6% 대비 평균 **{signed(mean - baseline)} pt**다.
- 반증한 것은 이 고정 lite acoustic protocol에서 자체 encoder의 평균 parity가 한 seed에 의존한다는 해석이다.
- 남은 불확실성은 fused 및 test 성능이다. 이번 판정은 val acoustic 한정이다.
- 투자 판정은 사전등록한 평균 parity 확인이다. 이번 사전등록은 보조 지표인 lite-19 acoustic의 seed-spread/parity를 확인해 주지표 개선 기준 ②를 충족하지 않았고, 기존 test fused R@1m은 동료 대비 −1.1 pt [−3.0, +0.8]로 동등했으며(`results/test_eval_from_emb_colleague_vs_mine.json`), Cycle 7의 같은 acoustic 경향도 WIN 1로 기록했다."""
    headline = (
        f"Q3 4-seed lite acoustic {100 * values.min():.1f}–{100 * values.max():.1f}% "
        f"(mean {100 * mean:.2f}, SD {100 * sd:.2f}) vs 동료 {100 * baseline:.1f} — "
        "seed-robust slight edge on acoustic-only; test fused parity → 등급 1"
    )
    close_report("q3", grade, headline, body, [(result, result.name)])


def close_q4():
    result, judge = OUT / "scratch40_pairs.json", OUT / "lite_fused_eval_scratch40.json"
    _, deltas, decision, table = paired_cycle("q4", result, judge)
    body = f"""{table}

- 배운 점은 scratch 40 epoch의 두 seed Δacoustic 평균이 **{signed(deltas.mean())} pt**라는 점이다.
- 반증 여부는 각 seed의 +2.0 pt와 CI 조건으로 판단했다. 사전등록 판정은 **{decision}**이다.
- 남은 불확실성은 다른 초기값과 데이터에서의 효과다.
- 투자 판정은 **{decision}**이다. 이 실험의 두 seed는 WIN 2의 seed 조건과 test 실행 조건을 충족하지 않는다."""
    close_report("q4", int(decision == "Go"), f"Q4 scratch 40 epoch, {decision}", body,
                 [(result, result.name), (judge, judge.name)])


def close_cycle18():
    result = DEST / "eval.json"
    data = read_json(result)
    assert data["split"] == "val" and data["cells"] == 3961 and data["primary_encoder"] == "colleague"
    primary = data["encoders"]["colleague"]
    lift, ci = primary["observed_b_minus_a"], primary["observed_paired_query_ci95"]
    decision = "Kill" if lift <= 0 else "Go" if lift >= .10 and ci[0] > 0 else "Unknown"
    assert data["decision"] == decision == primary["delta_rule"]
    table = ["| Encoder | (a) % | (b) % | (c) % | (d) % | Δ observed pt [95% CI] | Δ reverse pt [95% CI] |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in data["encoders"].items():
        assert row["queries"] == 680
        arms = row["acoustic_R1m"]
        values = [arms[key] for key in ("a_observed_floorplan", "b_observed_furnished", "c_twin_floorplan", "d_twin_furnished")]
        formatted = " | ".join(f"{100 * value:.2f}" for value in values)
        table.append(f"| {name} | {formatted} | {signed(row['observed_b_minus_a'])} {interval(row['observed_paired_query_ci95'])} | "
                     f"{signed(row['reverse_d_minus_c'])} {interval(row['reverse_paired_query_ci95'])} |")
    recovery = primary["fraction_of_twin_gap_recovered"]
    recovery_text = f"{100 * recovery:.1f}%" if recovery is not None else "양의 ceiling gap이 없어 계산 대상 없음"
    next_step = "Changwoo에게 추가 val scene 2개와 fused 평가를 요청한다." if decision == "Go" else "추가 scene 및 fused 실행은 보류한다."
    body = "\n".join(table) + f"""

- 배운 점은 3,961개 셀과 680개 동일 질의에서 동료 encoder의 (b)−(a)가 **{signed(lift)} pt**, 95% paired query CI **{interval(ci)} pt**, (c)−(a) 대비 회복 비율 **{recovery_text}**라는 점이다.
- 관측 질의의 가구 일치 bank 가설에 사전등록 기준을 적용한 결과는 **{decision}**이다.
- 음성 대조의 관측치는 (d)−(c) **{signed(primary['reverse_d_minus_c'])} pt**다. 사전 예측은 음수였다.
- 남은 불확실성은 scene 간 재현성과 canonical extrusion을 native stage로 바꾼 효과다.
- 투자 판정은 **{decision}**이다. {next_step}"""
    close_report("cycle18", int(lift > 0 and ci[0] > 0), f"Cycle 18 furnished bank {signed(lift)} pt, {decision}",
                 body, [(result, "furnished_bank_cycle18.json")])


def wait_for(path, alive, failed=None):
    while not path.is_file():
        if failed is not None and failed.is_file():
            return False
        if not alive():
            time.sleep(2)
            if not path.is_file():
                raise RuntimeError(f"Producer exited before writing {path}")
        else:
            time.sleep(30)
    return True


def process_alive(pid_file):
    pid = int(pid_file.read_text())
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def refresh_usage():
    git(BOARD, "pull", "--rebase", "origin", "main")
    usage = BOARD / "usage/n1-k.txt"
    base = usage.read_text().split(" CPU Cycle 18", 1)[0].rstrip()
    receipt, evaluation = DEST / "render.exit", DEST / "eval.json"
    terminal = None
    if receipt.exists():
        state = "render complete" if receipt.read_text().strip() == "0" else "render incomplete"
        if evaluation.exists():
            terminal = f"evaluated ({read_json(evaluation)['decision']})"
        elif state == "render incomplete":
            terminal = state
    else:
        state = f"render active (8 workers, PID {(DEST / 'render.pid').read_text().strip()})"
    state = terminal or state
    text = f"{base} CPU Cycle 18 {state}.\n"
    paths = []
    if text != usage.read_text():
        write_verified(usage, text.encode())
        paths.append("usage/n1-k.txt")
    if terminal:
        card = BOARD / "fallback/n1-k.md"
        old = card.read_text()
        lines = old.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith("**Cycle 18 RUNNING since "):
                _, _, remainder = line.partition(".** ")
                lines[i] = f"**Cycle 18 {terminal}.** {remainder}"
                write_verified(card, "".join(lines).encode())
                paths.append("fallback/n1-k.md")
                break
    if not paths:
        return
    git(BOARD, "-c", "user.name=n1-k", "-c", "user.email=branden.c.w.kang@gmail.com",
        "commit", "--only", "-m", "n1-k: update cycle 18 CPU status", "--", *paths)
    try:
        git(BOARD, "push", "origin", "main")
    except subprocess.CalledProcessError:
        git(BOARD, "pull", "--rebase", "origin", "main")
        git(BOARD, "push", "origin", "main")


def follow(cycle):
    if cycle == "cycle18":
        receipt = DEST / "render.exit"
        wait_for(receipt, lambda: process_alive(DEST / "render.pid"))
        status = DEST / "run/status.json"
        rc = int(receipt.read_text())
        if rc or read_json(status)["status"] != "complete":
            body = f"렌더 종료 코드 {rc}. 검증된 3,961개 전체를 확보하지 못해 acoustic 판정을 보류한다. 원인은 render 로그와 worker 결과에서 점검한다."
            close_report(cycle, 0, "Cycle 18 렌더 미완료, 판정 보류", body,
                         [(status, "furnished_bank_cycle18_render_status.json")] if status.exists() else [])
        else:
            if not (DEST / "eval.json").exists():
                subprocess.run([sys.executable, "-u", str(JU / "hssd_research/furnished_bank_eval.py")], check=True, cwd=JU)
            close_cycle18()
        refresh_usage()
    else:
        job = GPU_JOBS[cycle]
        done, failed = (JU / "queue" / folder / job for folder in ("done", "failed"))
        if wait_for(done, lambda: process_alive(JU / "queue/runner.pid"), failed=failed):
            close_q4()
        else:
            close_report("q4", 0, "Q4 scratch 40 epoch 미완료, 판정 보류",
                         f"Queue 종료 상태는 `{failed.read_text().strip()}`다. 사전등록 비교를 완료하지 못해 판정을 보류한다.", [])
        # The GPU runner may replace its usage line when it drains.
        for _ in range(12):
            if "Waiting for a ready job" in (JU / "queue/state").read_text():
                break
            time.sleep(5)
        refresh_usage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", choices=(*GPU_JOBS, "cycle18"))
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        if args.cycle not in ("q4", "cycle18"):
            parser.error("--wait is for q4 and cycle18")
        follow(args.cycle)
    else:
        if args.cycle in GPU_JOBS and not (JU / "queue/done" / GPU_JOBS[args.cycle]).is_file():
            raise SystemExit(f"Missing queue completion marker for {args.cycle}")
        {"q2": close_q2, "q3": close_q3, "q4": close_q4, "cycle18": close_cycle18}[args.cycle]()


if __name__ == "__main__":
    main()
