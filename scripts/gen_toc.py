"""Markdown ファイルの目次（## と ### の見出し）を生成して標準出力に出す。

使い方:
    python scripts/gen_toc.py docs/design.md

出力をコピーして、design.md の「## 目次」の下にある一覧と差し替える。
ファイル自体は書き換えない。

リンク先（#以降）は、GitHub と VS Code のプレビューが見出しから作る
アンカーの規則に合わせている:
  - 小文字にする
  - 文字・数字・アンダースコア・ハイフン・空白以外の記号を消す
    （例: 「（」「）」「・」「.」「/」「`」）
  - 空白をハイフンにする
  - 同じ見出しが 2 回目以降に出てきたら末尾に -1, -2 ... を付ける
"""

import re
import sys
import unicodedata


def slug(text: str) -> str:
    """見出しの文字列をアンカー（#以降の部分）に変換する。"""
    text = text.replace("`", "").strip().lower()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)  # 例: "Lo"=文字, "Nd"=数字, "Ps"=開き括弧
        if ch in " -" or cat[0] in "LMN" or cat == "Pc":
            out.append("-" if ch == " " else ch)
    return "".join(out)


def build_toc(lines: list[str]) -> list[str]:
    seen: dict[str, int] = {}  # アンカーごとの出現回数（重複対策）
    toc = []
    in_code = False
    for line in lines:
        # コードブロック（``` で囲まれた部分）の中の # は見出しではない
        if re.match(r"^\s*(```|~~~)", line):
            in_code = not in_code
            continue
        if in_code:
            continue

        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        level, text = len(m.group(1)), m.group(2)

        # 重複の数え方は目次に載せない見出し（# や ####）も含めて行う
        base = slug(text)
        n = seen.get(base, 0)
        seen[base] = n + 1
        anchor = base if n == 0 else f"{base}-{n}"

        if text == "目次":  # 目次自身は載せない
            continue
        if level in (2, 3):
            indent = "  " * (level - 2)  # ### は 1 段字下げ
            toc.append(f"{indent}- [{text}](#{anchor})")
    return toc


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/gen_toc.py <markdown file>")
    with open(sys.argv[1], encoding="utf-8") as f:
        lines = f.read().split("\n")
    print("\n".join(build_toc(lines)))


if __name__ == "__main__":
    main()
