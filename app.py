# -*- coding: utf-8 -*-
# app.py —— 对话型文件问答助手（Streamlit + DeepSeek + RAG 检索，微信式气泡）
import contextlib
import hashlib
import hmac
import json
import os
import re
import sys
import tempfile
import threading
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import streamlit as st
import docx
import pdfplumber
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))

MAX_DISPLAY_CHARS = 200000   # 侧边栏"查看全文"最多显示这么多字
MAX_TURNS = 20               # 每个会话最多提问次数
TOP_K = 4                    # 每次检索取最相关的几段
SCORE_THRESHOLD = 0.3        # 低于这个相似度，当作"没搜到"
CHUNK_TARGET = 200           # 每段目标字数
CHUNK_MAX = 400              # 每段最大字数
SUMMARY_WORDS = ("总结", "概括", "摘要", "概述", "主要内容", "讲了什么")
BROAD_WORDS = (
    "金额", "价格", "费用", "保证金", "负责人", "时间", "日期", "期限",
    "资质", "资格", "业绩", "要求", "条件", "评分", "分值", "权重",
    "废标", "投标人", "付款", "比例",
)
REF_WORDS = ("它", "这个", "那个", "上述", "前面", "其中", "这些", "那些", "呢", "还有", "然后")
PRONOUN_WORDS = ("它", "这个", "那个", "上述", "这些", "那些", "其中")


def get_setting(name, local_file=None):
    """优先读 Streamlit secrets，其次环境变量，最后本地文件。"""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name].strip()
    if local_file and os.path.exists(local_file):
        return open(local_file, encoding="utf-8").read().lstrip("\ufeff").strip()
    return ""


API_KEY = get_setting("DEEPSEEK_API_KEY", os.path.join(HERE, "api_key.txt"))
APP_PASSWORD = get_setting("APP_PASSWORD")


def get_users():
    """从 Secrets 的 [users] 读取「用户名 -> 密码」。"""
    try:
        raw = st.secrets["users"]
        return {str(k): str(v) for k, v in raw.items()}
    except Exception:
        return {}


USERS = get_users()


def verify_password(stored, given):
    """密码对比。支持明文，也支持以 sha256: 开头的哈希值。"""
    if stored.startswith("sha256:"):
        return hmac.compare_digest(
            stored[7:].encode("utf-8"),
            hashlib.sha256(given.encode("utf-8")).hexdigest().encode("utf-8"),
        )
    return hmac.compare_digest(stored.encode("utf-8"), given.encode("utf-8"))


def clear_chat_state():
    """清空当前用户的对话与文档状态。"""
    st.session_state.messages = []
    st.session_state.doc_full = ""
    st.session_state.doc_name = ""
    st.session_state.count = 0
    st.session_state.rag_chunks = []
    st.session_state.rag_embeddings = None
    st.session_state.pop("clarify", None)
    st.session_state.pop("ref_clarify", None)
    st.session_state.pop("pending_question", None)
    st.session_state.pop("clarify_choice", None)
    st.session_state.pop("ref_choice", None)
    st.session_state.pop("skip_ref", None)


def _split_sentences(text):
    parts = re.split(r"(?<=[。！？；!?;\n])", text)
    return [p.strip() for p in parts if p.strip()]


def make_chunks(blocks, source, target=CHUNK_TARGET, max_len=CHUNK_MAX):
    """把若干段落/句子拼成 150~400 字的小段，并标注来源。"""
    chunks = []
    buf = ""
    for block in blocks:
        for sent in _split_sentences(block):
            if len(sent) > max_len:
                for k in range(0, len(sent), target):
                    piece = sent[k:k + target]
                    if buf:
                        chunks.append({"text": buf, "source": source})
                        buf = ""
                    chunks.append({"text": piece, "source": source})
                continue
            if len(buf) + len(sent) <= max_len:
                buf = buf + sent if buf else sent
            else:
                if buf:
                    chunks.append({"text": buf, "source": source})
                buf = sent
    if buf:
        chunks.append({"text": buf, "source": source})
    return chunks


def read_file(path, display_name=None):
    """返回 (全文, 分块列表)。分块 = [{"text": ..., "source": ...}, ...]"""
    lower = path.lower()
    name = display_name or os.path.basename(path)
    if lower.endswith(".docx"):
        doc = docx.Document(path)
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append("  |  ".join(c.text for c in row.cells))
        full = "\n".join(lines)
        chunks = make_chunks([x for x in lines if x.strip()], name)
        return full, chunks
    if lower.endswith(".pdf"):
        pages = []
        chunks = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                t = page.extract_text() or ""
                pages.append(t)
                if t.strip():
                    chunks.extend(make_chunks([t], f"{name} 第 {i} 页"))
        return "\n".join(pages), chunks
    raise RuntimeError("只支持 .docx 和 .pdf")


def extract_uploaded(uploaded):
    suffix = os.path.splitext(uploaded.name)[1].lower()
    if suffix not in (".docx", ".pdf"):
        raise RuntimeError(
            f"不支持「{suffix}」。请上传 .docx 或 .pdf；如果是老的 .doc，"
            "请用 Word「另存为」.docx 后再传。"
        )
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(uploaded.getvalue())
            temp_path = f.name
        return read_file(temp_path, uploaded.name)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass


@st.cache_resource(show_spinner=False)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-small-zh-v1.5")


def build_index(chunks):
    model = get_embedder()
    texts = [c["text"] for c in chunks]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def keyword_scores(chunks, question):
    """按关键词/数字在片段中的命中率打分。"""
    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]+", question)
    if not tokens:
        return [0.0] * len(chunks)
    out = []
    for c in chunks:
        text = c["text"]
        hit = sum(1 for t in tokens if t in text)
        out.append(hit / len(tokens))
    return out


def retrieve_candidates(chunks, embeddings, question, top_n=20):
    """混合召回：向量相似度 + 关键词命中，返回去重后的候选下标。"""
    model = get_embedder()
    q = model.encode(
        ["为这个句子生成表示以用于检索相关文章：" + question],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sims = (embeddings @ q.T).ravel()

    vector_idx = [int(i) for i in sims.argsort()[::-1][:top_n] if sims[i] >= SCORE_THRESHOLD]

    kw = keyword_scores(chunks, question)
    kw_idx = []
    for j in sorted(range(len(chunks)), key=lambda x: kw[x], reverse=True)[:top_n]:
        if kw[j] > 0:
            kw_idx.append(j)

    seen = set()
    candidates = []
    for i in vector_idx + kw_idx:
        if i not in seen:
            seen.add(i)
            candidates.append(i)
    return candidates


def rerank_candidates(chunks, candidate_indices, question, top_k=TOP_K):
    """用 DeepSeek 对候选片段重排序，返回最相关的 top_k 个片段。"""
    if not candidate_indices:
        return []
    if len(candidate_indices) <= top_k:
        return [chunks[i] for i in candidate_indices]

    items = "\n\n".join(
        f"[{n}] {chunks[i]['text']}" for n, i in enumerate(candidate_indices)
    )
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": "你是检索结果重排序器，只输出 JSON。"},
                {
                    "role": "user",
                    "content": (
                        f"问题：{question}\n\n候选片段（编号在方括号里）：\n{items}\n\n"
                        f"请选出与问题最相关的 {top_k} 个片段，按相关度从高到低排序。"
                        '只返回 JSON：{"top": [编号1, 编号2, ...]}'
                    ),
                },
            ],
        )
        data = json.loads(resp.choices[0].message.content)
        top = data.get("top", [])
    except Exception:
        top = []

    picked = []
    seen = set()
    for n in top:
        try:
            n = int(n)
        except Exception:
            continue
        if 0 <= n < len(candidate_indices) and n not in seen:
            seen.add(n)
            picked.append(chunks[candidate_indices[n]])
    if not picked:
        return [chunks[i] for i in candidate_indices[:top_k]]
    return picked[:top_k]


def rewrite_query(question, history):
    """结合对话历史，把含指代/省略的追问改写成独立问题。"""
    if not history:
        return question
    q = question.strip()
    if not any(w in q for w in REF_WORDS):
        return question
    recent = history[-6:]
    ctx = "\n".join(f"{m['role']}：{m['content']}" for m in recent)
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "你把用户的追问改写成不依赖上下文、可以独立理解的完整问题。只输出改写后的问题，不要解释。",
                },
                {
                    "role": "user",
                    "content": f"对话历史：\n{ctx}\n\n当前问题：{question}\n\n改写后的问题：",
                },
            ],
        )
        new_q = resp.choices[0].message.content.strip()
        return new_q or question
    except Exception:
        return question


def needs_reference(question, history):
    """问题里含指代词，且存在历史对话时，需要先确认指代对象。"""
    if not history:
        return False
    q = question.strip()
    return any(w in q for w in PRONOUN_WORDS)


def detect_reference_candidates(question, history):
    """从对话历史里找出用户可能指代的 1~3 个具体对象。"""
    if not history:
        return []
    recent = history[-6:]
    ctx = "\n".join(f"{m['role']}：{m['content']}" for m in recent)
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": "你是对话理解助手，只输出 JSON。"},
                {
                    "role": "user",
                    "content": (
                        f"对话历史：\n{ctx}\n\n用户当前问题：{question}\n\n"
                        "这个问题里可能有指代词（它/这个/那个/上述…）。"
                        "请根据对话历史，列出用户最可能指代的 1~3 个具体对象"
                        "（用简短的中文标签，尽量用对话里出现过的说法）。"
                        '只返回 JSON：{"candidates": ["对象1", "对象2"]}'
                    ),
                },
            ],
        )
        data = json.loads(resp.choices[0].message.content)
        cands = data.get("candidates", [])
    except Exception:
        return []
    result = []
    for c in cands:
        c = str(c).strip()
        if c and c not in result:
            result.append(c)
    return result[:3]


def is_summary_question(q):
    return any(w in q for w in SUMMARY_WORDS)


def is_broad_question(q):
    """问题很短、只说了宽泛概念（金额/负责人等）时，先让用户选具体方面。"""
    q = q.strip().strip("？?。.!！，,")
    if not q:
        return False
    return len(q) <= 6 and any(w in q for w in BROAD_WORDS)


def generate_clarify_options(chunks, embeddings, question):
    """根据检索到的片段，让 AI 列出几个相关的具体方面，供用户选择。"""
    indices = retrieve_candidates(chunks, embeddings, question, 20)
    hits = [chunks[i] for i in indices[:8]]
    if not hits:
        return []
    ctx = "\n\n".join(f"[来源：{c['source']}]\n{c['text']}" for c in hits)
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model="deepseek-chat",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "你是文件问答助手，只输出合法 JSON。"},
            {
                "role": "user",
                "content": (
                    f"用户想知道「{question}」相关内容。根据下面的文档片段，"
                    "列出与这个问题相关的几个具体方面（最多 6 个），每个用简短的中文标签"
                    "（例如：合同金额、投标保证金、最高投标限价）。"
                    '只返回 JSON，格式：{"options": ["标签1", "标签2"]}\n\n' + ctx
                ),
            },
        ],
    )
    try:
        data = json.loads(resp.choices[0].message.content)
        opts = data.get("options", [])
    except Exception:
        return []
    result = []
    for o in opts:
        o = str(o).strip()
        if o and o not in result:
            result.append(o)
    return result[:6]


def sample_chunks(chunks, k=8):
    if len(chunks) <= k:
        return chunks
    step = len(chunks) / k
    return [chunks[int(i * step)] for i in range(k)]


def _start_ticker(placeholder, label):
    """后台每 0.1 秒刷新「思考中 X.Xs」。返回 (停止事件, 线程)。"""
    from streamlit.runtime.scriptrunner_utils.script_run_context import (
        add_script_run_ctx,
        get_script_run_ctx,
    )

    ctx = get_script_run_ctx()
    stop = threading.Event()
    start = time.time()

    def ticker():
        try:
            add_script_run_ctx(threading.current_thread(), ctx)
        except Exception:
            return
        while not stop.is_set():
            try:
                placeholder.markdown(f"{label} {time.time() - start:.1f}s")
            except Exception:
                return
            time.sleep(0.1)

    t = threading.Thread(target=ticker, daemon=True)
    t.start()
    return stop, t


@contextlib.contextmanager
def thinking_timer(placeholder, label="思考中"):
    stop, t = _start_ticker(placeholder, label)
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=1.0)
        try:
            placeholder.empty()
        except Exception:
            pass


def build_messages(chunks, history):
    if chunks:
        ctx = "\n\n".join(f"[来源：{c['source']}]\n{c['text']}" for c in chunks)
        system = (
            "你是一个严谨的文件问答助手。你只能依据下面提供的【原文片段】回答。\n"
            "硬性规则：\n"
            "1. 不允许使用片段以外的知识、常识或推测。\n"
            "2. 每个结论都必须能在片段里找到依据，并注明出处（方括号里的来源）。\n"
            "3. 如果片段里没有答案，你只能回复这一句：文档里没提到。\n"
            "4. 不要猜测、不要补全、不要使用「可能」「大概」这类推测词。\n"
            "5. 引用出处时，文件名和页码必须原样照抄片段标签里的内容；页码一律使用标签里的 PDF 页序，不要使用正文里的页码数字。\n"
            "\n\n【原文片段开始】\n" + ctx + "\n【原文片段结束】"
        )
    else:
        system = "你是一个文件问答助手。目前没有检索到相关原文。"
    recent = history[-12:] if len(history) > 12 else history
    return [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"]} for m in recent
    ]


def stream_answer(chunks, history):
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    stream = client.chat.completions.create(
        model="deepseek-chat",
        messages=build_messages(chunks, history),
        stream=True,
        temperature=0,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def verify_grounded(context_chunks, question, answer):
    """让模型检查回答是否完全由原文片段支持。返回 (grounded, reason)。"""
    ctx = "\n\n".join(f"[来源：{c['source']}]\n{c['text']}" for c in context_chunks)
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": "你是严格的核查员，只输出 JSON。"},
                {
                    "role": "user",
                    "content": (
                        "问题：" + question
                        + "\n\n原文片段：\n" + ctx
                        + "\n\n回答：\n" + answer
                        + "\n\n判断：回答是否完全由原文片段支持？"
                        + '只返回 JSON：{"grounded": true/false, "reason": "..."}'
                    ),
                },
            ],
        )
        data = json.loads(resp.choices[0].message.content)
        return bool(data.get("grounded", False)), str(data.get("reason", ""))
    except Exception:
        return False, "核查失败"


def gather_evidence(hits, messages, max_messages=6):
    """当前检索片段 + 最近历史回答引用过的片段（去重）。"""
    seen = set()
    evidence = []
    for r in hits:
        key = (r.get("source", ""), r.get("text", ""))
        if key not in seen:
            seen.add(key)
            evidence.append(r)
    for m in messages[-max_messages:]:
        for r in (m.get("refs") or []):
            key = (r.get("source", ""), r.get("text", ""))
            if key not in seen:
                seen.add(key)
                evidence.append(r)
    return evidence


# ================= 页面 =================
st.set_page_config(page_title="文件问答助手", layout="centered")

# 微信式气泡样式
st.html(
    """
    <style>
    div[class*="st-key-u_"] {
        width: fit-content !important;
        max-width: 78% !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        background: #F9A8D4 !important;
        border-radius: 12px 2px 12px 12px !important;
        padding: 9px 13px !important;
    }
    div[class*="st-key-a_"] {
        width: fit-content !important;
        max-width: 78% !important;
        margin-left: 0 !important;
        margin-right: auto !important;
        background: #FFF1F7 !important;
        border: 1px solid #F9A8D4 !important;
        border-radius: 2px 12px 12px 12px !important;
        padding: 9px 13px !important;
    }
    </style>
    """
)

# ---- 状态初始化（放在登录前，登录时就用得上） ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_full" not in st.session_state:
    st.session_state.doc_full = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "count" not in st.session_state:
    st.session_state.count = 0
if "rag_chunks" not in st.session_state:
    st.session_state.rag_chunks = []
if "rag_embeddings" not in st.session_state:
    st.session_state.rag_embeddings = None

# ---- 登录门禁：每个用户用自己的用户名 + 密码 ----
if not st.session_state.get("user"):
    if USERS:
        st.title("登录")
        st.caption("请输入你的用户名和密码")
        login_user = st.text_input("用户名", key="login_user")
        login_pwd = st.text_input("密码", type="password", key="login_pwd")
        if st.button("登录", type="primary"):
            if login_user in USERS and verify_password(USERS[login_user], login_pwd):
                clear_chat_state()
                st.session_state.user = login_user
                st.rerun()
            else:
                st.error("用户名或密码错误")
        st.stop()
    elif APP_PASSWORD:
        # 兜底：没配 [users] 时，用原来的共享密码
        st.title("请输入访问密码")
        pwd = st.text_input("访问密码", type="password")
        if st.button("进入", type="primary"):
            if pwd == APP_PASSWORD:
                clear_chat_state()
                st.session_state.user = "共享账号"
                st.rerun()
            else:
                st.error("密码不正确")
        st.stop()
    else:
        st.error("还没有配置账号。请在 Streamlit Secrets 里加上 [users] 段落。")
        st.stop()

if not API_KEY or "粘贴" in API_KEY:
    st.error("还没有配置 DeepSeek API Key。请设置 DEEPSEEK_API_KEY（云端）或 api_key.txt（本地）。")
    st.stop()

# ---- 侧边栏 ----
with st.sidebar:
    st.caption(f"当前用户：{st.session_state.get('user', '')}")
    if st.button("退出登录", width="stretch"):
        clear_chat_state()
        st.session_state.pop("user", None)
        st.rerun()

    st.header("操作")
    if st.button("新建对话", type="primary", width="stretch"):
        clear_chat_state()
        st.rerun()
    st.caption("上传文件：在下方聊天框点左侧的附件按钮选择 Word/PDF。")
    if st.session_state.doc_name:
        st.caption(f"当前文档：{st.session_state.doc_name}")
        st.caption(
            f"全文 {len(st.session_state.doc_full)} 字，切分 {len(st.session_state.rag_chunks)} 段"
        )
        st.caption("引用里的页码为 PDF 页序。")
        with st.expander("查看全文"):
            st.text_area(
                "全文",
                st.session_state.doc_full[:MAX_DISPLAY_CHARS],
                height=300,
                disabled=True,
                label_visibility="collapsed",
            )
    st.caption(f"本会话已提问：{st.session_state.count} / {MAX_TURNS}")

# ---- 先取输入，用于判断"是否刚开始" ----
prompt = st.chat_input(
    "上传文件或输入问题（点左侧附件按钮传 Word/PDF）",
    accept_file=True,
    file_type=["docx", "pdf", "doc"],
    submit_mode="disable",
)

if prompt is not None:
    st.session_state.pop("clarify", None)   # 用户直接输了新问题，取消之前的澄清
    st.session_state.pop("ref_clarify", None)

# ---- 标题：没有历史且本次没提交时才显示 ----
if not st.session_state.messages and prompt is None:
    st.title("文件问答助手")
    st.caption("上传 Word/PDF，然后像聊天一样提问")

# ---- 历史对话（微信气泡） ----
for i, msg in enumerate(st.session_state.messages):
    key = f"u_{i}" if msg["role"] == "user" else f"a_{i}"
    with st.container(key=key):
        st.markdown(msg["content"])
        if msg.get("file"):
            st.caption(f"文件：{msg['file']}")
        if msg.get("refs"):
            with st.expander("查看引用的原文"):
                for r in msg["refs"]:
                    st.caption(f"来源：{r['source']}")
                    st.text(r["text"])

# ---- 澄清：宽泛问题先列几个相关方面 ----
clarify = st.session_state.get("clarify")
if clarify and prompt is None:
    with st.container(key="a_clarify"):
        st.markdown(f"你问的是「**{clarify['question']}**」的哪一方面？（可多选）")
        choice = st.pills(
            "请选择你想了解的具体方面（可多选）",
            clarify["options"],
            selection_mode="multi",
            key="clarify_choice",
            label_visibility="collapsed",
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("按选中的回答", key="clarify_confirm", disabled=not choice):
                st.session_state.clarify = None
                st.session_state.pop("clarify_choice", None)
                selected = "、".join(choice) if isinstance(choice, (list, tuple)) else str(choice)
                st.session_state.pending_question = f"{clarify['question']}：{selected}"
                st.rerun()
        with c2:
            if st.button("都不是，我重新问", key="clarify_cancel"):
                st.session_state.clarify = None
                st.session_state.pop("clarify_choice", None)
                st.rerun()

# ---- 指代确认：把"它/这个"指代的对象先问清楚 ----
ref = st.session_state.get("ref_clarify")
if ref and prompt is None:
    with st.container(key="a_ref"):
        st.markdown(f"你说的「**{ref['question']}**」里，指的是下面哪一个？")
        choice = st.pills(
            "请选择指代对象（单选）",
            ref["candidates"],
            selection_mode="single",
            key="ref_choice",
            label_visibility="collapsed",
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("就是它，回答", key="ref_confirm", disabled=not choice):
                st.session_state.ref_clarify = None
                st.session_state.pop("ref_choice", None)
                st.session_state.pending_question = f"关于「{choice}」：{ref['question']}"
                st.session_state.skip_ref = True
                st.rerun()
        with c2:
            if st.button("都不是，我重新说", key="ref_cancel"):
                st.session_state.ref_clarify = None
                st.session_state.pop("ref_choice", None)
                st.rerun()

# ---- 处理新输入（含澄清后的追问） ----
question = None
files = []
if prompt is not None:
    question = getattr(prompt, "text", "") or ""
    files = getattr(prompt, "files", []) or []
else:
    pending = st.session_state.pop("pending_question", None)
    if pending:
        question = pending

if question is not None:
    user_text = question

    # 1) 处理上传的文件：切分 + 建检索索引
    if files:
        uploaded = files[0]
        try:
            new_text, new_chunks = extract_uploaded(uploaded)
        except Exception as e:
            st.error(f"读取文件失败：{e}")
            st.stop()
        if not new_text.strip():
            st.error("没读到文字：这个文件很可能是扫描件/图片版 PDF，里面没有文字层，AI 无法处理。")
            st.stop()
        idx_slot = st.empty()
        try:
            with thinking_timer(idx_slot, "思考中"):
                embeddings = build_index(new_chunks)
        except ImportError:
            st.error(
                "缺少 sentence-transformers。请在 requirements.txt 里加上 sentence-transformers 并重新部署"
                "（本地运行：py -m pip install sentence-transformers）。"
            )
            st.stop()
        except Exception as e:
            st.error(f"建立向量索引失败：{e}")
            st.stop()
        st.session_state.doc_full = new_text
        st.session_state.doc_name = uploaded.name
        st.session_state.rag_chunks = new_chunks
        st.session_state.rag_embeddings = embeddings

    # 2) 次数限制
    if st.session_state.count >= MAX_TURNS:
        st.warning("本会话提问次数已达上限。请点左侧「新建对话」或刷新页面重新开始。")
        st.stop()

    if not st.session_state.rag_chunks:
        st.info("请先上传一份 Word/PDF 文件，再提问。")
        st.stop()

    default_summary = False
    if not user_text:
        if files:
            user_text = "请帮我总结这份文件的要点。"
            default_summary = True
        else:
            user_text = "请先上传一份文件。"

    # 2.5) 宽泛问题：先列几个相关方面，让用户选
    if not default_summary and is_broad_question(user_text):
        clarify_slot = st.empty()
        try:
            with thinking_timer(clarify_slot, "思考中"):
                options = generate_clarify_options(
                    st.session_state.rag_chunks,
                    st.session_state.rag_embeddings,
                    user_text,
                )
        except Exception:
            options = []
        if len(options) >= 2:
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": user_text,
                    "file": (files[0].name if files else None),
                }
            )
            st.session_state.clarify = {"question": user_text, "options": options}
            st.session_state.pop("clarify_choice", None)
            st.rerun()

    # 2.6) 指代确认：问题含指代词时，先确认指代对象
    skip_ref = st.session_state.pop("skip_ref", False)
    if (not default_summary and not skip_ref and needs_reference(user_text, st.session_state.messages)):
        ref_slot = st.empty()
        try:
            with thinking_timer(ref_slot, "思考中"):
                ref_cands = detect_reference_candidates(user_text, st.session_state.messages)
        except Exception:
            ref_cands = []
        if len(ref_cands) >= 2:
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": user_text,
                    "file": (files[0].name if files else None),
                }
            )
            st.session_state.ref_clarify = {"question": user_text, "candidates": ref_cands}
            st.session_state.pop("ref_choice", None)
            st.rerun()

    # 3) 查询改写（指代确认过的就不再改写）→ 混合召回 → 重排序
    search_slot = st.empty()
    with thinking_timer(search_slot, "思考中"):
        if skip_ref:
            search_query = user_text
        else:
            search_query = rewrite_query(user_text, st.session_state.messages)
        cand = retrieve_candidates(
            st.session_state.rag_chunks,
            st.session_state.rag_embeddings,
            search_query,
            20,
        )
        hits = rerank_candidates(
            st.session_state.rag_chunks,
            cand,
            search_query,
            TOP_K,
        ) if cand else []
    if not hits and (default_summary or is_summary_question(user_text)):
        hits = sample_chunks(st.session_state.rag_chunks, 8)
    if not hits:
        st.info("没有搜到相关原文，可以试试文件里用到的关键词。")
        st.stop()

    st.session_state.count += 1
    user_index = len(st.session_state.messages)
    st.session_state.messages.append(
        {"role": "user", "content": user_text, "file": (files[0].name if files else None)}
    )

    with st.container(key=f"u_{user_index}"):
        st.markdown(user_text)
        if files:
            st.caption(f"文件：{files[0].name}")

    # 4) 生成回复（只把检索到的片段发给 AI）
    with st.container(key=f"a_{user_index + 1}"):
        answer_slot = st.empty()
        try:
            with thinking_timer(answer_slot, "思考中"):
                response = st.write_stream(
                    stream_answer(hits, st.session_state.messages)
                )
        except Exception as e:
            st.error(f"AI 调用失败：{e}")
            response = None

        # 后验核查：回答是否完全由原文支持（同时参考历史回答引用过的片段）
        if response:
            evidence = gather_evidence(hits, st.session_state.messages, 6)
            verify_slot = st.empty()
            with thinking_timer(verify_slot, "思考中"):
                grounded, reason = verify_grounded(evidence, user_text, response)
            if not grounded:
                st.warning(f"⚠️ 这个回答可能缺少原文依据：{reason}")

        with st.expander("查看引用的原文"):
            for r in hits:
                st.caption(f"来源：{r['source']}")
                st.text(r["text"])
    if response:
        st.session_state.messages.append(
            {"role": "assistant", "content": response, "refs": hits}
        )
