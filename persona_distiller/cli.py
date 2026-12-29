from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .analyzer import distill_chat
from .config import load_config, public_channels, resolve_api_key
from .exporter import export_profile
from .llm import LLMError
from .models import ParseError
from .parsers import parse_chat_bytes
from .server import run_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recenther",
        description="RecentHer：从聊天记录中蒸馏人物画像、情绪模式、共同记忆与角色提示词",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="启动本地 Web 界面与 API（默认）")
    serve.add_argument("--config", default=None, help="YAML 配置文件路径")
    serve.add_argument("--host", default=None, help="监听地址，默认读取配置")
    serve.add_argument("--port", type=int, default=None, help="监听端口，默认读取配置")
    serve.add_argument("--open", action="store_true", help="启动后自动打开浏览器")

    distill = subparsers.add_parser("distill", help="在命令行直接蒸馏聊天文件")
    distill.add_argument("input", help="聊天记录文件路径")
    distill.add_argument("--config", default=None, help="YAML 配置文件路径")
    distill.add_argument("--channel", default=None, help="API 渠道 ID，默认读取配置")
    distill.add_argument(
        "--speaker",
        action="append",
        default=[],
        help="要蒸馏的对象昵称，可重复指定",
    )
    distill.add_argument("--all", action="store_true", help="蒸馏所有参与者")
    distill.add_argument(
        "--format", choices=("md", "json", "yaml"), default="md", help="输出格式"
    )
    distill.add_argument("--output", "-o", default=None, help="输出文件路径")

    channels = subparsers.add_parser("channels", help="查看已配置的 AI 渠道")
    channels.add_argument("--config", default=None, help="YAML 配置文件路径")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    if not raw_args:
        raw_args = ["serve"]
    args = parser.parse_args(raw_args)
    command = args.command or "serve"

    if command == "serve":
        return _serve(args)
    if command == "distill":
        return _distill(args)
    if command == "channels":
        return _channels(args)
    parser.print_help()
    return 1


def _serve(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.open:
        host = args.host or config.get("app", {}).get("host", "127.0.0.1")
        port = args.port or config.get("app", {}).get("port", 8765)
        webbrowser.open(f"http://{host}:{port}")
    run_server(config, host=args.host, port=args.port)
    return 0


def _distill(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"错误：找不到输入文件 {input_path}", file=sys.stderr)
        return 2
    config = load_config(args.config)
    data = input_path.read_bytes()
    try:
        parse_result = parse_chat_bytes(data, filename=input_path.name)
        participants = parse_result.participants()
        available = [participant.name for participant in participants]
        if args.all:
            selected = available
        elif args.speaker:
            selected = args.speaker
            missing = [item for item in selected if item not in available]
            if missing:
                print("错误：以下对象不在聊天记录中：" + "、".join(missing), file=sys.stderr)
                print("可用对象：" + "、".join(available), file=sys.stderr)
                return 2
        else:
            print("请使用 --speaker 指定蒸馏对象，或使用 --all。", file=sys.stderr)
            print("可用对象：" + "、".join(available), file=sys.stderr)
            return 2
        result = distill_chat(parse_result, selected, args.channel, config)
    except (ParseError, ValueError, LLMError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        import json

        payload = json.dumps(result, ensure_ascii=False, indent=2)
    elif args.format == "yaml":
        import yaml

        payload = yaml.safe_dump(result, allow_unicode=True, sort_keys=False)
    else:
        sections = []
        for profile in result["profiles"]:
            content, _, _ = export_profile(profile, "md")
            sections.append(content.decode("utf-8"))
        payload = "\n\n---\n\n".join(sections)
        warnings = result.get("meta", {}).get("warnings", [])
        if warnings:
            print("提示：" + "；".join(warnings), file=sys.stderr)

    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
        print(f"已写入 {output_path}")
    else:
        print(payload)
    return 0


def _channels(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    for item in public_channels(config):
        status = "已就绪" if item["configured"] else f"缺少密钥（{item.get('key_env') or 'api_key'}）"
        print(f"{item['id']:12s} {item['type']:18s} {item['model'] or '-':24s} {status}  {item['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

