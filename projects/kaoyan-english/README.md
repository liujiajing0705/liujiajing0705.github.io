# 考研英语助手

专为考研英语备考设计的单文件 HTML 应用。

## 功能

- **词汇背诵**：**9461 个考研词汇**（含 108 个核心词 + 9353 扩展词），每词配释义、例句、翻译、记忆提示
- **艾宾浩斯遗忘曲线**：自动安排复习（1/2/4/7/15/30 天间隔）
- **作文模板**：5 篇标准应用文（建议信/邀请信/道歉信/感谢信/投诉信），配全文翻译 + 提示词背诵法
- **每日推送**：可配置的词汇 + 作文模板推送，按周轮换 5 种作文类型
- **学习统计**：柱状图 + 热力图 + 进度追踪
- **复习提醒**：逾期检测 + 自动提醒

## 文件结构

```
kaoyan-english/
├── 考研英语助手.html   (主程序)
├── words_extra.js       (9353 扩展词汇，含例句/翻译/记忆提示)
├── rag_app.py           (Python RAG 问答系统)
├── agent_app.py         (Python AI Agent 系统：LangChain + DeepSeek)
└── README.md
```

## 技术

- HTML/CSS/JS + Python（RAG + Agent）
- LangChain + DeepSeek（AI Agent）
- localStorage 持久化
- TF-IDF 语义检索（RAG）
- AI 辅助开发（代码生成 + 图标生成 + 调试修复）

