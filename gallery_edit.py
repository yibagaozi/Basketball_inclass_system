"""手动整理注册库：查看、合并重复的人、删除错误的人。每次修改前自动整库备份。

在算法仓库根目录运行（只用标准库）：

  python gallery_edit.py list    <课程id>                 # 每人样本数、姓名、缩略图
  python gallery_edit.py merge   <课程id> stu_03 stu_17   # stu_17 是 stu_03 的重复：样本并入 stu_03，删除 stu_17
  python gallery_edit.py delete  <课程id> stu_22 stu_25   # 直接删除（缩略图里混了别人、或根本不是学生）
  python gallery_edit.py restore <课程id> <备份目录名>     # 撤销：恢复到某次备份

涉及的数据：
  data/enrollment/<课程id>/stu_XX/            注册样本（face_/body_/color_*.npy、meta.json）
  data/outputs/live/<课程id>/enrollment.json 注册页读取的学生列表
  data/outputs/live/<课程id>/enroll_preview/ 注册缩略图
备份在 data/enrollment_backup/<课程id>-<时间>/。改完要重启 CV 进程才会生效。
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ENROLL = Path("data") / "enrollment"
LIVE = Path("data") / "outputs" / "live"
BACKUP = Path("data") / "enrollment_backup"  # 不放在 data/enrollment 里，避免被当成注册库
KINDS = ("face", "body", "color")


def _gallery(session: str) -> Path:
    g = ENROLL / session
    if not g.is_dir():
        sys.exit(f"注册库不存在：{g}")
    return g


def _students(g: Path) -> list[str]:
    return sorted(p.name for p in g.iterdir() if p.is_dir())


def _name(g: Path, sid: str) -> str:
    try:
        return str(json.loads((g / sid / "meta.json").read_text(encoding="utf-8")).get("display_name") or "")
    except (OSError, ValueError):
        return ""


def _counts(d: Path) -> tuple[int, ...]:
    return tuple(len(list(d.glob(f"{k}_*.npy"))) for k in KINDS)


def _backup(session: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = BACKUP / f"{session}-{stamp}"
    n = 1
    while dst.exists():  # 同一秒内多次修改
        n += 1
        dst = BACKUP / f"{session}-{stamp}-{n}"
    shutil.copytree(ENROLL / session, dst / "enrollment")
    live = LIVE / session
    for name in ("enrollment.json", "enroll_preview"):
        src = live / name
        if src.is_dir():
            shutil.copytree(src, dst / name)
        elif src.is_file():
            shutil.copy2(src, dst / name)
    print(f"已备份 → {dst}")
    return dst


def _drop_from_live(session: str, sids: list[str]) -> None:
    meta = LIVE / session / "enrollment.json"
    if meta.is_file():
        doc = json.loads(meta.read_text(encoding="utf-8"))
        if isinstance(doc.get("student_ids"), list):
            doc["student_ids"] = [s for s in doc["student_ids"] if s not in sids]
            meta.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    for sid in sids:
        jpg = LIVE / session / "enroll_preview" / f"{sid}.jpg"
        if jpg.is_file():
            jpg.unlink()


def _check(g: Path, sids: list[str]) -> None:
    missing = [s for s in sids if not (g / s).is_dir()]
    if missing:
        sys.exit(f"不存在：{', '.join(missing)}（先用 list 查看）")


def cmd_list(session: str) -> None:
    g = _gallery(session)
    print(f"{g}：{len(_students(g))} 人")
    print(f"{'学号':<12}{'姓名':<10}{'人脸':>5}{'身体':>5}{'颜色':>5}  缩略图")
    for s in _students(g):
        f, b, c = _counts(g / s)
        jpg = LIVE / session / "enroll_preview" / f"{s}.jpg"
        print(f"{s:<12}{_name(g, s):<10}{f:>5}{b:>5}{c:>5}  {jpg.resolve() if jpg.exists() else '-'}")


def cmd_merge(session: str, keep: str, dups: list[str]) -> None:
    g = _gallery(session)
    if keep in dups:
        sys.exit("保留的学号不能同时出现在要合并的列表里")
    _check(g, [keep, *dups])
    _backup(session)
    for dup in dups:
        moved = 0
        for kind in KINDS:
            for src in sorted((g / dup).glob(f"{kind}_*.npy")):
                dst = g / keep / f"{kind}_m{dup}_{src.stem.split('_', 1)[1]}.npy"
                shutil.move(str(src), str(dst))
                moved += 1
        shutil.rmtree(g / dup)
        print(f"{dup} → {keep}：并入 {moved} 个样本，已删除 {dup}")
    _drop_from_live(session, dups)
    f, b, c = _counts(g / keep)
    print(f"{keep} 现在有 人脸 {f} / 身体 {b} / 颜色 {c} 个样本")


def cmd_delete(session: str, sids: list[str]) -> None:
    g = _gallery(session)
    _check(g, sids)
    _backup(session)
    for sid in sids:
        shutil.rmtree(g / sid)
        print(f"已删除 {sid}")
    _drop_from_live(session, sids)


def cmd_restore(session: str, name: str) -> None:
    src = BACKUP / name
    if not (src / "enrollment").is_dir():
        sys.exit(f"备份不存在：{src}")
    _backup(session)  # 恢复前也备份当前状态，便于反悔
    shutil.rmtree(ENROLL / session)
    shutil.copytree(src / "enrollment", ENROLL / session)
    live = LIVE / session
    live.mkdir(parents=True, exist_ok=True)
    if (src / "enrollment.json").is_file():
        shutil.copy2(src / "enrollment.json", live / "enrollment.json")
    if (src / "enroll_preview").is_dir():
        shutil.rmtree(live / "enroll_preview", ignore_errors=True)
        shutil.copytree(src / "enroll_preview", live / "enroll_preview")
    print(f"已恢复到 {src}")


def main() -> None:
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "list":
        cmd_list(a[1])
    elif len(a) >= 4 and a[0] == "merge":
        cmd_merge(a[1], a[2], a[3:])
    elif len(a) >= 3 and a[0] == "delete":
        cmd_delete(a[1], a[2:])
    elif len(a) == 3 and a[0] == "restore":
        cmd_restore(a[1], a[2])
    else:
        print(__doc__)
        sys.exit(1)
    if a[0] != "list":
        print("\n提醒：① 重启 CV 进程后生效；② 被删除/合并掉的学号如果在 edge 注册页绑定过学号，"
              "需要在 edge 的绑定表里删掉对应条目（见说明）。")


if __name__ == "__main__":
    main()
