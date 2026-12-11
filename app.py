# -*- coding: utf-8 -*-
# app.py —— 对话型文件问答助手（Streamlit + DeepSeek，微信式气泡）
import os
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

MAX_DOC_CHARS = 80000   # 发给模型的最大字符数（超长文档会截取）
MAX_TURNS = 20          # 每个会话最多提问次数（防刷）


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


def read_file(path):
    lower = path.lower()
    if lower.endswith(".docx"):
        doc = docx.Document(path)
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append("  |  ".join(c.text for c in row.cells))
        return "\n".join(lines)
    if lower.endswith(".pdf"):
        with pdfplumber.open(path) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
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
        return read_file(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass


def build_messages(doc_text, history):
    if doc_text:
        system = (
            "你是一个严谨的文件问答助手。用户上传了一份文档，你要只根据这份文档的内容回答，"
            "不要编造文档里没有的信息。如果文档里没有答案，就直说「文档里没提到」。"
            "\n\n【文档内容开始】\n" + doc_text + "\n【文档内容结束】"
        )
    else:
        system = "你是一个文件问答助手。用户还没有上传文档，请提醒他先上传 Word 或 PDF 文件。"
    recent = history[-12:] if len(history) > 12 else history
    return [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"]} for m in recent
    ]


def stream_answer(doc_text, history):
    client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
    stream = client.chat.completions.create(
        model="deepseek-chat",
        messages=build_messages(doc_text, history),
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def with_thinking_timer(placeholder, generator):
    """在生成器运行期间，用后台线程实时显示"我在想了，等我 X.Xs"，结束自动消失。"""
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
                placeholder.markdown(f"我在想了，等我 {time.time() - start:.1f}s")
            except Exception:
                return
            time.sleep(0.1)

    t = threading.Thread(target=ticker, daemon=True)
    t.start()
    try:
        for chunk in generator:
            yield chunk
    finally:
        stop.set()
        t.join(timeout=1.0)
        try:
            placeholder.empty()
        except Exception:
            pass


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

# ---- 密码门禁 ----
if APP_PASSWORD and not st.session_state.get("authed"):
    st.title("请输入访问密码")
    pwd = st.text_input("访问密码", type="password")
    if st.button("进入", type="primary"):
        if pwd == APP_PASSWORD:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("密码不正确")
    st.stop()

if not API_KEY or "粘贴" in API_KEY:
    st.error("还没有配置 DeepSeek API Key。请设置 DEEPSEEK_API_KEY（云端）或 api_key.txt（本地）。")
    st.stop()

# ---- 状态初始化 ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""
if "doc_full" not in st.session_state:
    st.session_state.doc_full = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "count" not in st.session_state:
    st.session_state.count = 0

# ---- 侧边栏 ----
with st.sidebar:
    st.header("操作")
    if st.button("新建对话", type="primary", width="stretch"):
        st.session_state.messages = []
        st.session_state.doc_text = ""
        st.session_state.doc_full = ""
        st.session_state.doc_name = ""
        st.session_state.count = 0
        st.rerun()
    st.caption("上传文件：在下方聊天框点左侧的附件按钮选择 Word/PDF。")
    if st.session_state.doc_name:
        st.caption(f"当前文档：{st.session_state.doc_name}")
        st.caption(f"全文共 {len(st.session_state.doc_full)} 字")
        with st.expander("查看全文"):
            st.text_area(
                "全文",
                st.session_state.doc_full,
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

# ---- 处理新输入 ----
if prompt is not None:
    user_text = getattr(prompt, "text", "") or ""
    files = getattr(prompt, "files", []) or []

    # 1) 处理上传的文件
    if files:
        uploaded = files[0]
        try:
            new_text = extract_uploaded(uploaded)
        except Exception as e:
            st.error(f"读取文件失败：{e}")
            st.stop()
        if not new_text.strip():
            st.error("没读到文字：这个文件很可能是扫描件/图片版 PDF，里面没有文字层，AI 无法处理。")
            st.stop()
        st.session_state.doc_full = new_text
        st.session_state.doc_name = uploaded.name
        if len(new_text) > MAX_DOC_CHARS:
            st.session_state.doc_text = new_text[:MAX_DOC_CHARS]
            st.caption(
                f"全文 {len(new_text)} 字，超出单次上限，本次用前 {MAX_DOC_CHARS} 字回答。"
            )
        else:
            st.session_state.doc_text = new_text

    # 2) 次数限制
    if st.session_state.count >= MAX_TURNS:
        st.warning("本会话提问次数已达上限。请点左侧「新建对话」或刷新页面重新开始。")
        st.stop()

    if not user_text:
        user_text = "请帮我总结这份文件的要点。" if files else "（请先上传一份文件）"

    st.session_state.count += 1
    user_index = len(st.session_state.messages)
    st.session_state.messages.append(
        {"role": "user", "content": user_text, "file": (files[0].name if files else None)}
    )

    # 你的消息：右侧粉色气泡
    with st.container(key=f"u_{user_index}"):
        st.markdown(user_text)
        if files:
            st.caption(f"文件：{files[0].name}")

    # AI 的消息：左侧浅粉色气泡（思考时实时计时）
    with st.container(key=f"a_{user_index + 1}"):
        timer_slot = st.empty()
        try:
            response = st.write_stream(
                with_thinking_timer(
                    timer_slot,
                    stream_answer(st.session_state.doc_text, st.session_state.messages),
                )
            )
        except Exception as e:
            st.error(f"AI 调用失败：{e}")
            response = None
    if response:
        st.session_state.messages.append({"role": "assistant", "content": response})
