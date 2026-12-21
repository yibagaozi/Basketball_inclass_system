#!/usr/bin/env python3
"""课后复核：每节课的人物卡片（绑定学号）和动作片段（判定类型、提示语）。

先用 diag_identity.py --save-poses --save-pieces 跑过这节课（eval_suite.py run --review 会自动带上），然后：

  python scripts/review.py build --diag full1_909104f8 [--calib-dir auto] [--roster 名单.xlsx]
  python scripts/review.py serve            # 浏览器打开 http://127.0.0.1:8770/ ，边做边自动保存
  python scripts/review.py collect          # 汇总各节课的绑定与判定 → data/outputs/review/_summary/
  python scripts/review.py add-staff --diag full1_909104f8 --card P07   # 把页面上教师的卡片加进注册库，标为教师

build 只用 CPU：从保存的姿态离线复现直播的动作识别（同一套代码），按边缘端 checkpoints.yaml
重算提示语，每类动作最多抽 --per-type 个，从 cam_03 录像截片段；把每条轨迹按 ≤3 秒切的小段
按衣着聚成人物卡片。页面不用服务器也能直接双击打开（进度存浏览器里，完成后点“导出”）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_build(args: argparse.Namespace) -> None:
    from src.review.build import build, review_root

    if args.roster:
        cmd_roster(argparse.Namespace(file=args.roster))
    link_thr = None if str(args.link_thr).lower() in ("off", "none") else float(args.link_thr)
    if args.action_types:
        from src.action.registry import parse_action_types

        try:
            parse_action_types(args.action_types)
        except ValueError as exc:
            sys.exit(f"--action-types：{exc}")
    for run in args.diag:
        print(f"[review] {run}", flush=True)
        build(run, name=args.name if len(args.diag) == 1 else None, calib=args.calib_dir, sync_json=args.sync_json,
              checkpoints=args.checkpoints, per_type=args.per_type, pad_s=args.pad, card_thr=args.card_thr,
              min_card_s=args.min_card_s, link_thr=link_thr, ffmpeg=args.ffmpeg, force=args.force,
              round_ms=args.round_ms, action_types=args.action_types,
              skip_actions=args.no_actions, skip_cards=args.no_cards,
              log=lambda m, r=run: print(f"[review] {r[-8:]} {m}", flush=True))
    print(f"[review] 全部课程 → {review_root() / 'index.html'}", flush=True)


def cmd_roster(args: argparse.Namespace) -> None:
    from src.review.build import review_root
    from src.review.roster import load_roster_file
    from src.review.server import save_roster

    res = load_roster_file(Path(args.file))
    if not res["students"]:
        sys.exit(f"{args.file} 里没有找到“学号 + 姓名”（学号须为 10 位数字）")
    root = review_root()
    root.mkdir(parents=True, exist_ok=True)
    save_roster(root, res["students"], Path(args.file).name)
    print(f"[review] 名单 {len(res['students'])} 人（跳过 {res['skipped']} 行，重复 {res['duplicates']}）"
          f" → {root / 'roster.json'}", flush=True)


def cmd_serve(args: argparse.Namespace) -> None:
    from src.review.build import review_root, write_root_index
    from src.review.server import serve

    root = review_root()
    root.mkdir(parents=True, exist_ok=True)
    write_root_index(root)
    serve(root, host=args.host, port=args.port)


def cmd_collect(args: argparse.Namespace) -> None:
    from src.review.build import review_root
    from src.review.collect import collect

    s = collect(review_root())
    print(f"[review] {len(s['classes'])} 节课有结果；身份真值 {s['truth_pieces']} 段", flush=True)
    for t, c in sorted(s["types"].items()):
        n = c.get("judged", 0)
        print(f"  {t}: 判定 {n}，类型对 {c.get('type_ok', 0)}，不是动作 {c.get('not_action', 0)}，"
              f"其他类型 {c.get('other_type', 0)}", flush=True)
    for k, c in sorted(s["checkpoints"].items()):
        print(f"  提示 {k}: 判定 {c.get('judged', 0)}，恰当 {c.get('ok', 0)}", flush=True)
    print(f"[review] → {review_root() / '_summary'}", flush=True)


def cmd_add_staff(args: argparse.Namespace) -> None:
    from src.review.staff import add_staff_from_cards

    if args.samples < 1:
        sys.exit("--samples 至少为 1")
    add_staff_from_cards(args.diag, args.card, name=args.name, gallery=args.gallery, samples=args.samples,
                         log=lambda m: print(f"[review] {m}", flush=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="由诊断结果生成一节或几节课的复核页面")
    b.add_argument("--diag", nargs="+", required=True, help="诊断名（data/outputs/diag/<名>），可多个")
    b.add_argument("--name", default=None, help="输出目录名（默认 日期_课程前8位）")
    b.add_argument("--calib-dir", default="auto",
                   help="球场标定目录；auto = data/calibration 下最新的 live_*；none = 不算角度")
    b.add_argument("--sync-json", default=None, help="机位时间偏移（默认三路录像同时开始，偏移 0）")
    b.add_argument("--checkpoints", default=None, help="提示语词表：checkpoints.yaml 或边缘端 jar（默认用随附副本）")
    b.add_argument("--per-type", type=int, default=40, help="每类动作最多抽几个（默认 40）")
    b.add_argument("--pad", type=float, default=1.5, help="片段前后各多留几秒（默认 1.5）")
    b.add_argument("--card-thr", type=float, default=0.7, help="人物卡片合并阈值，越高越严（默认 0.7）")
    b.add_argument("--link-thr", default="0.5",
                   help="同一条轨迹相邻小段相似度不低于这个值就算同一人、先并在一起（默认 0.5；off = 不按轨迹合并）")
    b.add_argument("--min-card-s", type=float, default=15.0, help="出场少于这么多秒的卡片不显示（默认 15）")
    b.add_argument("--round-ms", type=float, default=600.0, help="复现时每隔多少毫秒跑一轮动作检测（默认 600）")
    b.add_argument("--action-types", default=None,
                   help="按本节课练的动作复现（同直播 run --action-types）：如 free_throw 或 shot；默认读 live.yaml")
    b.add_argument("--ffmpeg", default=None, help="ffmpeg 可执行文件（默认在 PATH 里找）")
    b.add_argument("--roster", default=None, help="顺便导入学生名单（.xlsx / .csv）")
    b.add_argument("--force", action="store_true", help="重新复现动作、重截片段")
    b.add_argument("--no-actions", action="store_true", help="只做人物卡片")
    b.add_argument("--no-cards", action="store_true", help="只做动作")
    b.set_defaults(func=cmd_build)
    r = sub.add_parser("roster", help="导入学生名单（.xlsx / .csv，含学号、姓名两列）")
    r.add_argument("file")
    r.set_defaults(func=cmd_roster)
    s = sub.add_parser("serve", help="打开本地服务，页面自动保存")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 局域网其他电脑也能打开")
    s.add_argument("--port", type=int, default=8770)
    s.set_defaults(func=cmd_serve)
    c = sub.add_parser("collect", help="汇总各节课的绑定与判定")
    c.set_defaults(func=cmd_collect)
    a = sub.add_parser("add-staff", help="把复核页上教师的人物卡片加进注册库（staff_NN），标为教师")
    a.add_argument("--diag", required=True, help="这张复核页用的诊断名")
    a.add_argument("--card", nargs="+", required=True, help="教师的卡片编号（页面上每张卡片的粗体编号，如 P07），可多张")
    a.add_argument("--name", default=None, help="复核页目录名（默认 日期_课程前8位）")
    a.add_argument("--gallery", default=None, help="加到哪个注册库（默认这次诊断用的注册库）")
    a.add_argument("--samples", type=int, default=8,
                   help="取多少个样本（默认 8，和学生注册时一样多；只取 cam_03，不够才用其他机位）")
    a.set_defaults(func=cmd_add_staff)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
