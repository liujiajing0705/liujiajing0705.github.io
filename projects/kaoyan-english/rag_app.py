#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
考研英语 RAG 问答助手 — 9602 词 + 5 篇作文模板
完全离线，零下载零依赖
"""

import streamlit as st
import numpy as np
import json
import os

st.set_page_config(page_title="考研英语 RAG 问答", page_icon="📚", layout="wide")

# ========== 加载词库 ==========
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

@st.cache_data
def load_words():
    """加载考研词汇（9602 词）"""
    path = os.path.join(DATA_DIR, "kaoyan_words.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_essays():
    """加载 5 篇作文模板"""
    return {
        "建议信": {"text": "Dear Sir/Madam,\n\nI am writing to express my sincere concern regarding the issue of campus food waste. As a student who frequently dines at the cafeteria, I have observed that a significant amount of food is being thrown away on a daily basis.\n\nI would like to put forward a few practical suggestions. First, the cafeteria could introduce smaller portion sizes at reduced prices, which would allow students to purchase only what they can consume. Second, awareness campaigns should be launched to remind students of the importance of cherishing food. Third, implementing a reward system for those who finish their meals might also be effective.\n\nI sincerely hope that my suggestions will be taken into consideration. I believe that with collective efforts, we can make a difference in reducing food waste on campus.\n\nI am looking forward to your favorable reply.\n\nYours sincerely,\nLi Ming", "translation": "尊敬的先生/女士：\n\n我写信是为了表达我对校园食物浪费问题的真诚关切。\n\n我想提出几条实用的建议。首先，食堂可以提供更小份量的餐食。其次，应发起宣传活动。第三，对吃完餐食的学生实施奖励制度。\n\n我真诚希望我的建议能被予以考虑。\n此致\n敬礼\n李明"},
        "邀请信": {"text": "Dear Professor Smith,\n\nI am writing to extend a warm invitation to you to attend the annual Academic Forum on Artificial Intelligence, which will be held at our university on October 15th, 2026.\n\nThe forum will feature presentations from renowned scholars in the field and will cover topics ranging from machine learning to ethical AI. Your participation would greatly enrich the discussions.\n\nThe event will take place in the Main Auditorium from 9:00 a.m. to 5:00 p.m. All expenses will be covered by our university.\n\nWe sincerely hope you can accept our invitation.\n\nYours sincerely,\nLi Ming", "translation": "尊敬的史密斯教授：\n\n我写信是为了诚挚邀请您参加将于2026年10月15日在我校举办的年度人工智能学术论坛。\n\n论坛将邀请知名学者进行演讲，涵盖从机器学习到AI伦理等主题。\n\n活动将于上午9点至下午5点在主礼堂举行。所有费用将由我校承担。\n\n我们真诚希望您能接受我们的邀请。\n此致\n敬礼\n李明"},
        "道歉信": {"text": "Dear Tom,\n\nI am writing to express my sincere apology for failing to attend the meeting that was scheduled for last Friday. I deeply regret that I was unable to be present.\n\nThe reason for my absence was that I was involved in an unexpected emergency. My roommate suddenly fell ill and had to be rushed to the hospital. I had to accompany him and stayed at the hospital until his family arrived.\n\nTo make up for my absence, I have already contacted my colleagues and obtained the meeting minutes.\n\nOnce again, I sincerely apologize for any trouble I have caused.\n\nYours sincerely,\nLi Ming", "translation": "亲爱的汤姆：\n\n我写信是为了对未能出席上周五的会议表达我真诚的歉意。\n\n我缺席的原因是遇到了突发紧急情况。我的室友突然生病被紧急送往医院。\n\n为弥补缺席，我已经联系了同事并拿到了会议纪要。\n\n再次为我造成的麻烦真诚道歉。\n此致\n敬礼\n李明"},
        "感谢信": {"text": "Dear Professor Wang,\n\nI am writing to express my heartfelt gratitude for your invaluable guidance and support during my thesis writing. Your expertise and patience have made a profound impact on my academic journey.\n\nWhen I first embarked on this research, I was uncertain about the direction. It was your insightful suggestions that helped me clarify my research questions and refine my methodology.\n\nI will always treasure the knowledge and skills I have gained under your supervision. I hope to have the opportunity to reciprocate your kindness in the future.\n\nOnce again, thank you for your unwavering support.\n\nYours sincerely,\nLi Ming", "translation": "尊敬的王教授：\n\n我写信是为了对您在论文写作期间给予的宝贵指导表示衷心的感谢。\n\n当我最初着手这项研究时，正是您富有见地的建议帮助我明确了研究问题。\n\n我会永远珍惜在您指导下获得的知识。\n\n再次感谢您的支持。\n此致\n敬礼\n李明"},
        "投诉信": {"text": "Dear Manager,\n\nI am writing to lodge a formal complaint regarding the electronic dictionary I purchased from your online store on June 20th, 2026. The product has failed to meet the advertised standards.\n\nUpon receiving the device, I discovered several issues. First, the screen displays a noticeable flickering. Second, the battery lasts only two hours on a full charge. Third, the pronunciation function malfunctions intermittently.\n\nI would like to request either a full refund or a replacement with a new, properly functioning unit.\n\nI look forward to your prompt response.\n\nYours sincerely,\nLi Ming", "translation": "尊敬的经理：\n\n我写信是为了对2026年6月20日在贵网店购买的电子词典提出正式投诉。\n\n收到设备后，我发现屏幕闪烁、电池续航短、发音功能故障等问题。\n\n我要求全额退款或更换新机。\n\n期待您的及时回复。\n此致\n敬礼\n李明"}
    }


# ========== 构建知识库 ==========

@st.cache_resource
def build_knowledge_base():
    """构建知识库并计算 TF-IDF 向量"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    words = load_words()
    essays = load_essays()
    
    chunks = []
    
    # 所有单词作为知识片段（词 + 释义）
    for w in words:
        chunks.append({
            "text": f"【单词】{w['word']} — {w['meaning']}",
            "type": "word",
            "word": w["word"],
            "meaning": w["meaning"]
        })
    
    # 作文英文 + 中文
    for name, essay in essays.items():
        chunks.append({"text": f"【作文模板·{name}】\n{essay['text']}", "type": "essay_en", "essay_type": name})
        chunks.append({"text": f"【作文翻译·{name}】\n{essay['translation']}", "type": "essay_cn", "essay_type": name})
    
    # TF-IDF 向量化
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=5000)
    vectors = vectorizer.fit_transform(texts)
    
    return chunks, vectors, vectorizer, len(words), len(essays)


def search(query, chunks, vectors, vectorizer, top_k=5):
    """TF-IDF 相似度搜索"""
    q_vec = vectorizer.transform([query])
    scores = (vectors @ q_vec.T).toarray().flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_idx:
        results.append({
            "chunk": chunks[idx],
            "score": float(scores[idx]),
        })
    return results


# ========== Streamlit 界面 ==========

st.title("📚 考研英语 RAG 问答助手")
st.markdown("基于 **9602 个考研高频词汇** + **5 篇应用文模板** 的智能语义检索系统")

with st.sidebar:
    st.header("⚙️ 关于")
    st.info("使用 TF-IDF 字符级 n-gram 语义检索，完全本地运行，零下载零依赖。")
    st.markdown("**知识库规模**")
    words, essays = (0,0)
    with st.spinner("加载中..."):
        chunks, vectors, vec, word_count, essay_count = build_knowledge_base()
        words, essays = word_count, essay_count
    st.markdown(f"- 词汇：**{words}** 个（含释义）")
    st.markdown(f"- 作文：**{essays}** 篇（英文+中文翻译）")
    st.markdown(f"- 总计：**{len(chunks)}** 个知识片段")
    
    st.header("💡 试试这样问")
    st.markdown("- *abandon 什么意思*")
    st.markdown("- *找几个和「重要」相关的词*")
    st.markdown("- *建议信模板*")
    st.markdown("- *投诉信的关键句型*")

st.success(f"✅ 知识库已加载：{len(chunks)} 个知识片段")

query = st.text_input("🔍 输入你的问题", placeholder="例如：abandon 什么意思？")
col1, col2 = st.columns([1, 5])
with col1:
    top_k = st.number_input("返回条数", min_value=1, max_value=10, value=3)

if query:
    with st.spinner("🔎 正在搜索..."):
        results = search(query, chunks, vectors, vec, top_k=top_k)
    
    st.subheader("📋 检索结果")
    
    for i, r in enumerate(results):
        c = r["chunk"]
        score_pct = round(r["score"] * 100, 1)
        color = "#10b981" if score_pct > 50 else "#f59e0b" if score_pct > 30 else "#6b7280"
        
        with st.container(border=True):
            cols = st.columns([6, 1])
            with cols[0]:
                if c["type"] == "word":
                    st.markdown(f"**{c['word']}** — {c['meaning']}")
                elif "essay" in c["type"]:
                    label = "英文原文" if c["type"] == "essay_en" else "中文翻译"
                    st.markdown(f"**{c['essay_type']}**（{label}）")
                    lines = c["text"].split("\n")
                    st.markdown(lines[0]) if len(lines) > 0 else None
                    st.caption("（展开查看更多内容）")
            with cols[1]:
                st.markdown(f"<div style='text-align:center;font-size:24px;color:{color};'><strong>{score_pct}%</strong></div>", unsafe_allow_html=True)
                st.markdown(f"<div style='text-align:center;font-size:11px;color:#999;'>匹配度</div>", unsafe_allow_html=True)

st.divider()
st.caption("数据来源：考研红宝书词汇表（9602 词）+ 5 篇考研应用文模板 | 完全离线运行")
