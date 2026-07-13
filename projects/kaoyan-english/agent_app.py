#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
考研英语 AI Agent —— LangChain Agent + DeepSeek + ChromaDB
智能查词、查作文、翻译、出题的 Agent 系统
"""

import streamlit as st
import json, os, re

st.set_page_config(page_title="考研英语 AI Agent", page_icon="🤖", layout="wide")

# ========== 知识库 ==========
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

@st.cache_data
def load_words():
    """加载考研词汇（9602 词）"""
    path = os.path.join(DATA_DIR, "kaoyan_words.json")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

@st.cache_data
def load_essays():
    return {
        "建议信": {
            "text": "Dear Sir/Madam,\n\nI am writing to express my sincere concern regarding the issue of campus food waste...",
            "translation": "尊敬的先生/女士：\n\n我写信是为了表达我对校园食物浪费问题的真诚关切..."
        },
        "邀请信": {
            "text": "Dear Professor Smith,\n\nI am writing to extend a warm invitation to you to attend the annual Academic Forum on Artificial Intelligence...",
            "translation": "尊敬的史密斯教授：\n\n我写信是为了诚挚邀请您参加...年度人工智能学术论坛..."
        },
        "道歉信": {
            "text": "Dear Tom,\n\nI am writing to express my sincere apology for failing to attend the meeting...",
            "translation": "亲爱的汤姆：\n\n我写信是为了对未能出席...会议表达我真诚的歉意..."
        },
        "感谢信": {
            "text": "Dear Professor Wang,\n\nI am writing to express my heartfelt gratitude for your invaluable guidance...",
            "translation": "尊敬的王教授：\n\n我写信是为了对您在论文写作期间给予的宝贵指导表示衷心的感谢..."
        },
        "投诉信": {
            "text": "Dear Manager,\n\nI am writing to lodge a formal complaint regarding the electronic dictionary I purchased...",
            "translation": "尊敬的经理：\n\n我写信是为了对在贵网店购买的电子词典提出正式投诉..."
        }
    }


# ========== Agent 工具函数 ==========

def search_words(query: str) -> str:
    """搜索考研词汇。输入：单词或中文，输出：单词释义和例句"""
    words = load_words()
    q = query.lower().strip()

    # 精确匹配
    for w in words:
        if w['word'].lower() == q:
            return f"【{w['word']}】\n释义：{w['meaning']}"
        if w['meaning'] and q in w['meaning'].lower():
            return f"【{w['word']}】\n释义：{w['meaning']}"

    # 模糊匹配（前 5 个）
    results = []
    for w in words:
        if q in w['word'].lower() or (w['meaning'] and q in w['meaning'].lower()):
            results.append(f"{w['word']} — {w['meaning']}")
            if len(results) >= 5:
                break

    if results:
        return "找到以下相关词汇：\n" + "\n".join(results)
    return f"未找到 '{query}' 相关词汇，试试其他关键词。"


def search_essay(essay_type: str) -> str:
    """搜索考研应用文模板。输入：作文类型，输出：作文模板全文"""
    essays = load_essays()
    # 模糊匹配
    matches = []
    for name, content in essays.items():
        if essay_type in name or name in essay_type:
            matches.append((name, content))
    if not matches:
        return f"支持以下作文类型：{'、'.join(essays.keys())}。请输入具体类型。"
    name, content = matches[0]
    return f"【{name}】\n\n{content['text']}\n\n【中文翻译】\n\n{content['translation']}"


def translate(text: str) -> str:
    """中英互译。输入：需要翻译的文本，输出：翻译结果"""
    if re.search(r'[\u4e00-\u9fff]', text):
        return f"[中文→英文]\n{text}\n\n(请使用 Agent 的 LLM 能力进行翻译)"
    return f"[英文→中文]\n{text}\n\n(请使用 Agent 的 LLM 能力进行翻译)"


def generate_quiz(topic: str = "考研词汇") -> str:
    """生成考研英语测验题。输入：主题（词汇/作文/翻译），输出：测验题"""
    words = load_words()
    import random
    selected = random.sample(words, min(5, len(words)))
    quiz = f"【{topic} · 测验题】\n\n"
    for i, w in enumerate(selected):
        quiz += f"{i+1}. {w['word']} 的意思是？\n   A) 正在思考  B) 需要查词典  C) 见释义\n   答案：{w['meaning']}\n\n"
    return quiz


# ========== 构建 LangChain Agent ==========

@st.cache_resource
def build_agent(api_key: str):
    """构建 LangChain Agent"""
    from langchain_deepseek import ChatDeepSeek
    from langchain_core.tools import Tool
    from langchain_classic.agents import initialize_agent, AgentType

    # LLM
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0.3,
        max_tokens=2000,
    )

    # 工具定义
    tools = [
        Tool(name="查词汇", func=search_words,
             description="搜索考研英语词汇，输入单词或中文关键词，返回单词释义"),
        Tool(name="查作文", func=search_essay,
             description="搜索考研英语应用文模板，输入作文类型（建议信/邀请信/道歉信/感谢信/投诉信），返回模板全文"),
        Tool(name="翻译", func=translate,
             description="中英互译功能，输入需要翻译的文本"),
        Tool(name="出题", func=generate_quiz,
             description="生成考研英语测验题，输入主题（词汇/作文/翻译），输出测验题"),
    ]

    # Agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )

    return agent


# ========== Streamlit 界面 ==========

st.title("🤖 考研英语 AI Agent")
st.markdown("基于 **LangChain + DeepSeek + 9602 考研词汇** 的智能 Agent 系统")

# 侧边栏 - API Key
with st.sidebar:
    st.header("⚙️ 配置")
    api_key = st.text_input("DeepSeek API Key", type="password",
                            help="从 https://platform.deepseek.com 获取")
    if st.button("初始化 Agent"):
        if api_key:
            st.session_state.agent_ready = False
            with st.spinner("🔄 初始化 Agent..."):
                try:
                    st.session_state.agent = build_agent(api_key)
                    st.session_state.agent_ready = True
                    st.success("Agent 已就绪！")
                except Exception as e:
                    st.error(f"初始化失败：{e}")
        else:
            st.warning("请输入 API Key")

    st.divider()
    st.markdown("**知识库规模**")
    words = load_words()
    st.markdown(f"- 词汇：**{len(words)}** 个")
    st.markdown(f"- 作文：**5** 篇")

    st.divider()
    st.markdown("**💡 可以这样问**")
    st.markdown("- *解释 abandon 这个单词*")
    st.markdown("- *找和 economy 相关的词*")
    st.markdown("- *给我建议信的模板*")
    st.markdown("- *投诉信怎么写？*")
    st.markdown("- *出 3 道词汇题*")
    st.markdown("- *帮我翻译这句话*")

# 对话区
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.get("agent_ready"):
    if api_key:
        with st.spinner("🔄 正在初始化 Agent..."):
            try:
                st.session_state.agent = build_agent(api_key)
                st.session_state.agent_ready = True
                st.rerun()
            except Exception as e:
                st.error(f"初始化失败：{e}")
                st.info("请在左侧输入 DeepSeek API Key 并点击「初始化 Agent」")
    else:
        st.info("👈 请在左侧输入 DeepSeek API Key 并点击「初始化 Agent」")

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 聊天输入
if prompt := st.chat_input("问点关于考研英语的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.get("agent_ready"):
        with st.chat_message("assistant"):
            with st.spinner("🤔 Agent 正在思考..."):
                try:
                    agent = st.session_state.agent
                    response = agent.invoke({"input": prompt})
                    answer = response.get("output", str(response))
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                    # 显示思考过程
                    with st.expander("🧠 查看 Agent 思考过程"):
                        for step in response.get("intermediate_steps", []):
                            action = step[0]
                            obs = step[1]
                            st.caption(f"**工具**: {action.tool}")
                            st.caption(f"**输入**: {action.tool_input}")
                            st.caption(f"**输出**: {str(obs)[:200]}...")
                except Exception as e:
                    error_msg = f"❌ 出错：{e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    else:
        st.warning("请先在左侧输入 API Key 并初始化 Agent")
