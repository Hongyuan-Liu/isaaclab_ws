"""导出微信公众号发布稿件：批量生成高清 PNG 配图，并将源码相对链接转换为 Gitee 在线链接。

用法（工作区根目录）：
    projects/g1_locomotion/.venv/bin/python topics/export_wechat.py
    projects/g1_locomotion/.venv/bin/python topics/export_wechat.py --ref v1.0 --dpi 160

产物默认输出到 dist/wechat/（已被 .gitignore 排除，不修改原稿和原 SVG）。
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT = Path(__file__).resolve().parents[1]
TOPIC_DIR = ROOT / "topics" / "IsaacLab基础探究"
IMAGES_DIR = TOPIC_DIR / "images"

DEFAULT_REPO_URL = "https://gitee.com/lhy-2026-code/isaaclab_ws"

FIGURE_SPECS: list[tuple[str, tuple[tuple[str, str], ...]]] = [
    (
        "make_ch1_figures",
        (
            ("cover", "1-00-封面"),
            ("three_parties", "1-01-三方分工"),
            ("workflows", "1-02-两种写法"),
            ("env_step", "1-03-一个环境步"),
            ("knee", "1-04-左膝目标与响应"),
            ("parallel", "1-05-并行环境"),
        ),
    ),
    (
        "make_ch2_4_figures",
        (
            ("deps", "2-01-依赖分类"),
            ("checks", "2-02-三层检查"),
            ("list_row", "3-01-任务列表的一行"),
            ("action_sources", "3-02-动作来源"),
            ("internal_external", "4-01-内部任务与外部工程"),
            ("hardlink", "4-02-环境共享缓存"),
            ("registration", "4-03-任务注册"),
            ("composition", "7-01-配置组合"),
        ),
    ),
    (
        "make_ch5_6_9_figures",
        (
            ("knee_sources", "5-01-左膝参数来源"),
            ("knee_response", "6-01-左膝实测响应"),
            ("terrain_origins", "9-01-地图与环境原点"),
            ("timing", "9-02-仿真节奏"),
        ),
    ),
    (
        "make_ch8_figures",
        (
            ("construction", "8-01-构造顺序"),
            ("env_step", "8-02-一个环境步"),
        ),
    ),
    (
        "make_ch10_15_figures",
        (
            ("command_timeline", "10-01-命令时间线"),
            ("action_chain", "11-01-动作链路"),
            ("obs_layout", "12-01-观测排布"),
            ("gait_phase", "13-01-步态相位"),
            ("event_timing", "14-01-事件时机"),
            ("velocity_curriculum", "15-01-速度课程"),
        ),
    ),
    (
        "make_ch16_19_figures",
        (
            ("iteration", "16-01-一次训练迭代"),
            ("train_curves", "17-01-训练曲线"),
            ("export_boundary", "18-01-导出边界"),
        ),
    ),
    (
        "make_covers",
        tuple((f"cover{i}", f"{i}-00-封面") for i in range(2, 20)),
    ),
]

LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)]+)\)")


def render_pngs(png_dir: Path, dpi: int, force: bool = False) -> tuple[int, int]:
    """复用现有绘图脚本直接导出 PNG，不改写仓库中的 SVG 文件；默认跳过已存在且不旧于原 SVG 的 PNG。"""
    import matplotlib.pyplot as plt

    png_dir.mkdir(parents=True, exist_ok=True)
    if str(IMAGES_DIR) not in sys.path:
        sys.path.insert(0, str(IMAGES_DIR))

    base_mod = importlib.import_module("make_ch1_figures")
    rendered = 0
    skipped = 0
    total = sum(len(items) for _, items in FIGURE_SPECS)

    def save_png_only(fig, name, out_dir):
        nonlocal rendered
        fig.savefig(Path(out_dir) / f"{name}.png", dpi=dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        rendered += 1
        print(f"  [{rendered + skipped}/{total}] 生成 {name}.png", flush=True)

    base_mod.save = save_png_only
    for mod_name, items in FIGURE_SPECS:
        pending = []
        for fn_name, stem in items:
            png_path = png_dir / f"{stem}.png"
            svg_path = IMAGES_DIR / f"{stem}.svg"
            up_to_date = png_path.is_file() and (
                not svg_path.is_file() or png_path.stat().st_mtime >= svg_path.stat().st_mtime
            )
            if not force and up_to_date:
                skipped += 1
            else:
                pending.append(fn_name)
        if not pending:
            continue
        mod = importlib.import_module(mod_name)
        mod.save = save_png_only
        for fn_name in pending:
            getattr(mod, fn_name)(str(png_dir))
    return rendered, skipped


def build_gitee_url(repo_url: str, ref: str, rel_repo_path: str, fragment: str) -> str:
    encoded_path = "/".join(quote(part) for part in rel_repo_path.split("/"))
    url = f"{repo_url.rstrip('/')}/blob/{quote(ref)}/{encoded_path}"
    return f"{url}#{fragment}" if fragment else url


COVER_LINE_RE = re.compile(r"^(!\[[^\]]*\]\(images/[^)]+-00-封面\.png\))$", re.MULTILINE)
H1_LINE_RE = re.compile(r"^(# .+)$", re.MULTILINE)


def insert_top_banner(text: str, banner: str) -> str:
    """将系列与源码提示插入封面图正下方；无封面图（如附录）时插在 H1 标题正下方。"""
    if COVER_LINE_RE.search(text):
        return COVER_LINE_RE.sub(lambda m: f"{m.group(1)}\n\n{banner}", text, count=1)
    if H1_LINE_RE.search(text):
        return H1_LINE_RE.sub(lambda m: f"{m.group(1)}\n\n{banner}", text, count=1)
    return f"{banner}\n\n{text}"


def rewrite_markdown(text: str, src_file: Path, repo_url: str, ref: str, png_dir: Path, add_banner: bool) -> str:
    missing_pngs: list[str] = []

    def replace_link(match: re.Match[str]) -> str:
        bang, label, target = match.groups()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)

        path_part, _, fragment = target.partition("#")

        if bang == "!":
            if path_part.startswith("images/") and path_part.endswith(".svg"):
                png_rel = path_part[:-4] + ".png"
                if not (png_dir / Path(png_rel).name).is_file():
                    missing_pngs.append(png_rel)
                return f"![{label}]({png_rel})"
            return match.group(0)

        resolved = (src_file.parent / path_part).resolve()
        try:
            rel_repo = resolved.relative_to(ROOT).as_posix()
        except ValueError:
            return match.group(0)

        gitee_url = build_gitee_url(repo_url, ref, rel_repo, fragment)
        return f"[{label}]({gitee_url})"

    out = LINK_RE.sub(replace_link, text)
    if missing_pngs:
        raise FileNotFoundError(f"{src_file.name} 引用了缺失的 PNG：{', '.join(missing_pngs)}")

    if add_banner and src_file.name != "README.md":
        base_url = repo_url.rstrip("/")
        if ref == "main":
            repo_note = f"已开源至 Gitee：`{base_url}`（复制链接到浏览器打开）。"
        else:
            tree_url = f"{base_url}/tree/{quote(ref)}"
            repo_note = (
                f"已开源至 Gitee（版本 `{ref}`）：`{tree_url}`"
                f"（复制链接到浏览器打开；克隆后 `git checkout {ref}` 对齐本文代码）。"
            )
        banner = (
            "> **系列与配套源码**：本文属于《Isaac Lab 基础探究：从零上手 G1 平地速度跟踪》系列教程，"
            f"配套可运行工程 `projects/g1_locomotion` {repo_note}"
        )
        out = insert_top_banner(out, banner)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Gitee 仓库地址")
    parser.add_argument("--ref", default="main", help="链接指向的分支或标签名，建议正式发布时改为 tag 如 v1.0")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "wechat", help="导出目录")
    parser.add_argument("--dpi", type=int, default=150, help="导出 PNG 的分辨率（默认 150）")
    parser.add_argument("--skip-images", action="store_true", help="跳过图片检查与生成，仅重写 Markdown")
    parser.add_argument("--force-images", action="store_true", help="强制重新生成全部 PNG（忽略已有缓存）")
    parser.add_argument("--no-banner", action="store_true", help="不在封面图下方插入系列与 Gitee 源码说明")
    args = parser.parse_args()

    out_dir: Path = args.output
    png_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    skipped = 0
    if not args.skip_images:
        rendered, skipped = render_pngs(png_dir, dpi=args.dpi, force=args.force_images)

    md_files = sorted(TOPIC_DIR.glob("*.md"))
    expected_md_names = {f.name for f in md_files}
    for stale_md in out_dir.glob("*.md"):
        if stale_md.name not in expected_md_names:
            stale_md.unlink()
    for md_file in md_files:
        converted = rewrite_markdown(
            md_file.read_text(encoding="utf-8"),
            src_file=md_file,
            repo_url=args.repo_url,
            ref=args.ref,
            png_dir=png_dir,
            add_banner=not args.no_banner,
        )
        if "../../projects/" in converted:
            raise ValueError(f"{md_file.name} 仍残留相对源码路径")
        if ".svg)" in converted:
            raise ValueError(f"{md_file.name} 仍残留 SVG 图片链接")
        (out_dir / md_file.name).write_text(converted, encoding="utf-8")

    print(f"导出完成：{len(md_files)} 篇 Markdown，PNG 新生成 {rendered} 张 / 复用 {skipped} 张 → {out_dir}")


if __name__ == "__main__":
    main()
