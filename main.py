import os
import json
from pathlib import Path
from typing import List, Dict, Optional

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI


def setup_env() -> Optional[ChatOpenAI]:
    """加载 .env 并映射环境变量，初始化 ChatOpenAI。
    若未提供 API Key，则返回 None，后续将使用本地摘要降级策略。
    """
    load_dotenv()
    # 兼容统一命名：LLM_* → OPENAI_*
    if not os.getenv("OPENAI_API_KEY") and os.getenv("LLM_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.getenv("LLM_API_KEY")
    if not os.getenv("OPENAI_BASE_URL") and os.getenv("LLM_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = os.getenv("LLM_BASE_URL")

    model_name = os.getenv("LLM_MODEL", "gpt-4o")
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=model_name)
    else:
        return None


def fetch_html(
    url: str,
    timeout: float = 15.0,
    insecure: bool = False,
    user_agent: Optional[str] = None,
) -> Dict[str, str]:
    """抓取网页 HTML，返回 {url, html} 字典。支持多层回退策略：
    - 默认严格校验 SSL；
    - 若失败且设置了 insecure，则禁用验证重试；
    - 若为 https 且仍失败，尝试改用 http 回退；
    - 若遇到 403，尝试更换常见浏览器 UA 与增强头部。
    """
    default_ua = (
        user_agent
        or "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
           "AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/120.0.0.0 Safari/537.36"
    )
    base_headers = {
        "User-Agent": default_ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": os.getenv("FETCH_ACCEPT_LANGUAGE", "zh-CN,zh;q=0.9,en;q=0.8"),
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }
    headers = dict(base_headers)
    # 首次尝试：严格 SSL
    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return {"url": url, "html": resp.text}
    except Exception as e:
        # 针对 403 尝试更换 UA 与增强头部
        try:
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 403:
                alt_uas = [
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Gecko/20100101 Firefox/124.0",
                    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
                    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1",
                ]
                for ua in alt_uas:
                    alt_headers = dict(base_headers)
                    alt_headers["User-Agent"] = ua
                    alt_headers["Referer"] = "https://www.google.com/"
                    with httpx.Client(timeout=timeout, headers=alt_headers, follow_redirects=True) as client:
                        r2 = client.get(url)
                        try:
                            r2.raise_for_status()
                            print("[warn] 403 后更换 UA 成功：", ua)
                            return {"url": url, "html": r2.text}
                        except Exception:
                            pass
        except Exception:
            pass

        # 第二次：允许不安全 SSL
        if insecure:
            try:
                with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True, verify=False) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    print("[warn] SSL 验证已禁用，成功抓取：", url)
                    return {"url": url, "html": resp.text}
            except Exception:
                pass
        # 第三次：从 https 回退到 http
        if url.startswith("https://"):
            url_http = "http://" + url[len("https://"):]
            try:
                with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
                    resp = client.get(url_http)
                    resp.raise_for_status()
                    print("[warn] 已从 https 回退到 http：", url_http)
                    return {"url": url_http, "html": resp.text}
            except Exception:
                pass
        # 若仍失败则抛出原始错误
        raise e


def html_to_text(doc: Dict[str, str]) -> Dict[str, str]:
    """提取正文文本与标题，去掉脚本/样式。输入 {url, html}，输出 {url, title, text}。"""
    soup = BeautifulSoup(doc["html"], "html.parser")
    # 移除无关标签
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = soup.get_text("\n")
    # 文本清理：去掉多余空白与重复换行
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join([line for line in lines if line])
    return {"url": doc["url"], "title": title, "text": text}


def split_text(doc: Dict[str, str], chunk_size: int = 1500, overlap: int = 200) -> Dict[str, object]:
    """将长文本按字符数分块，返回 {url, title, chunks}。简单直观，适合入门。
    - chunk_size：每块最大字符数
    - overlap：相邻块的重叠字符数，帮助模型连接上下文
    """
    text = doc["text"]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return {"url": doc["url"], "title": doc["title"], "chunks": chunks}


def aggregate_summaries(items: List[Dict[str, str]]) -> Dict[str, object]:
    """聚合每段摘要结果为一个整体结构。输入为列表，每项包含 {short_summary, bullets}。"""
    bullets: List[str] = []
    short_summaries: List[str] = []
    for it in items:
        if it.get("bullets"):
            bullets.extend(it["bullets"])
        if it.get("short_summary"):
            short_summaries.append(it["short_summary"])
    overall = "\n".join(short_summaries)
    # 去重与裁剪要点
    seen = set()
    dedup_bullets = []
    for b in bullets:
        k = b.strip()
        if k and k not in seen:
            seen.add(k)
            dedup_bullets.append(k)
    return {"summary": overall.strip(), "bullets": dedup_bullets[:20]}


def save_outputs(meta: Dict[str, str], agg: Dict[str, object], raw_len: int) -> None:
    """保存 JSON 与 Markdown 输出到 output 目录。"""
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "url": meta.get("url"),
        "title": meta.get("title"),
        "summary": agg["summary"],
        "bullets": agg["bullets"],
        "raw_text_length": raw_len,
    }
    (output_dir / "output.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# {payload['title'] or '网页总结'}",
        f"- URL: {payload['url']}",
        f"- 原文长度: {payload['raw_text_length']} 字符",
        "",
        "## 总结",
        payload["summary"],
        "",
        "## 要点",
    ]
    md.extend([f"- {b}" for b in payload["bullets"]])
    (output_dir / "output.md").write_text("\n".join(md), encoding="utf-8")


def build_pipeline(llm: ChatOpenAI):
    """构建 LCEL 管道：抓取 → 提取 → 分块 → 映射总结 → 聚合。
    当 llm 为 None 时，自动降级为本地摘要（不调用外部 API）。
    """
    # 1) RunnableLambda 封装纯 Python 步骤
    fetch = RunnableLambda(lambda inp: fetch_html(
        inp["url"],
        timeout=inp.get("timeout", 15.0),
        insecure=inp.get("insecure", False),
        user_agent=inp.get("user_agent"),
    ))
    extract = RunnableLambda(html_to_text)
    split = RunnableLambda(split_text)

    # 2) 为每个分块定义总结链（LCEL：prompt | llm | parser）
    # 提示包括短摘要 + 要点（要求用中文且简洁）
    summarize_prompt = PromptTemplate.from_template(
        """
        请阅读以下文本片段，先用两句话给出简短摘要，再给出 3-6 条要点。
        输出格式：
        - 简短摘要：<两句话>
        - 要点：逐条列出，简洁中文
        文本片段：
        {chunk}
        """
    )
    # 若未配置 API Key，则使用本地摘要文本生成，保证可运行
    def naive_summary_text(chunk: str) -> str:
        # 取前两句作为简短摘要（按常见标点粗略切句）
        seps = ["。", "！", "!", "？", "?", "."]
        sentences: List[str] = []
        buf = ""
        for ch in chunk:
            buf += ch
            if ch in seps:
                s = buf.strip()
                if s:
                    sentences.append(s)
                buf = ""
        if buf.strip():
            sentences.append(buf.strip())
        short = " ".join(sentences[:2]) or (chunk[:180] + ("..." if len(chunk) > 180 else ""))
        # 要点：取前 5 行非空文本片段，简化提取
        lines = [l.strip() for l in chunk.splitlines() if l.strip()]
        points = [l[:120] + ("..." if len(l) > 120 else "") for l in lines[:5]]
        out = [f"- 简短摘要：{short}", "- 要点："] + [f"- {p}" for p in points]
        return "\n".join(out)

    summarize_chain = (
        summarize_prompt | llm | StrOutputParser()
        if llm is not None
        else RunnableLambda(lambda inp: naive_summary_text(inp["chunk"]))
    )

    def parse_summary(text: str) -> Dict[str, object]:
        """把模型输出解析为 {short_summary, bullets}。非常简单的解析规则，适合入门。"""
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        summary = []
        bullets: List[str] = []
        mode = None
        for l in lines:
            if l.startswith("- 简短摘要："):
                mode = "summary"
                s = l.replace("- 简短摘要：", "").strip()
                if s:
                    summary.append(s)
            elif l.startswith("- 要点："):
                mode = "bullets"
            else:
                if mode == "summary":
                    summary.append(l)
                elif mode == "bullets":
                    if l.startswith("-"):
                        bullets.append(l[1:].strip())
                    else:
                        bullets.append(l)
        return {"short_summary": " ".join(summary).strip(), "bullets": bullets}

    parse_chain = RunnableLambda(lambda s: parse_summary(s))

    # 3) 将每个分块映射为总结结构
    #   输入：{"url", "title", "chunks"}
    #   输出：列表，每项 {short_summary, bullets}
    mapped = RunnableLambda(
        lambda doc: [
            parse_chain.invoke(summarize_chain.invoke({"chunk": ch}))
            for ch in doc["chunks"]
        ]
    )

    # 4) 聚合所有分块的总结
    aggregate = RunnableLambda(aggregate_summaries)

    # 5) 组合：同时返回 metadata 原始信息与聚合结果
    return fetch | extract | RunnableParallel({
        "metadata": RunnableLambda(lambda d: {"url": d["url"], "title": d["title"], "raw_text": d["text"]}),
        "chunks": split,
    }) | RunnableLambda(lambda out: {
        "meta": out["metadata"],
        "agg": aggregate.invoke(mapped.invoke({
            "url": out["metadata"]["url"],
            "title": out["metadata"]["title"],
            "chunks": out["chunks"]["chunks"],
        })),
    })


def main():
    import argparse
    parser = argparse.ArgumentParser(description="LCEL Web Reader Demo")
    parser.add_argument("--url", required=True, help="要抓取的网页 URL")
    parser.add_argument("--timeout", type=float, default=15.0, help="抓取超时（秒）")
    parser.add_argument("--insecure", action="store_true", help="网络异常时禁用 SSL 验证并尝试 http 回退")
    parser.add_argument("--user-agent", default=None, help="自定义请求的 User-Agent（可用于绕过部分站点的403）")
    args = parser.parse_args()

    llm = setup_env()
    pipeline = build_pipeline(llm)
    result = pipeline.invoke({
        "url": args.url,
        "timeout": args.timeout,
        "insecure": args.insecure,
        "user_agent": args.user_agent,
    })

    meta = result["meta"]
    agg = result["agg"]
    save_outputs(meta, agg, raw_len=len(meta.get("raw_text", "")))

    print("\n读取完成：")
    print(json.dumps({
        "url": meta.get("url"),
        "title": meta.get("title"),
        "summary_len": len(agg.get("summary", "")),
        "bullets_count": len(agg.get("bullets", [])),
    }, ensure_ascii=False, indent=2))
    print("输出文件：output/output.json 与 output/output.md")


if __name__ == "__main__":
    main()