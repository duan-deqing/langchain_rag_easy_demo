# LangChain RAG 项目

基于 LangChain 和通义千问实现的检索增强生成（RAG）问答系统。该项目能够基于本地知识库文档进行智能问答，支持文档自动更新和向量库智能管理。

## 功能特点

- 📚 **智能文档处理**：支持 TXT 和 PDF 格式的文档加载
- 🔍 **向量检索**：使用 Chroma 向量数据库进行语义检索
- 🤖 **大语言模型**：集成通义千问大模型进行智能问答
- 🔄 **自动更新**：自动检测文档变更并更新向量库
- 🛡️ **异常处理**：完善的错误处理和异常捕获机制
- 💬 **交互式问答**：命令行交互式问答界面

## 技术栈

- **LangChain**: 大模型应用开发框架
- **通义千问**: 阿里云大语言模型
- **Chroma**: 向量数据库
- **DashScope Embeddings**: 文本嵌入模型

## 项目依赖

本项目使用以下 Python 库及其指定版本：

| 库名称                   | 版本  | 说明                                           |
| ------------------------ | ----- | ---------------------------------------------- |
| langchain_chroma         | 1.1.0 | LangChain 与 Chroma 向量数据库的集成模块       |
| langchain_community      | 0.4.1 | LangChain 社区集成模块，包含各种第三方服务集成 |
| langchain_core           | 1.3.0 | LangChain 核心模块，提供基础抽象和接口         |
| langchain_text_splitters | 1.1.2 | LangChain 文本切分模块，用于将文档分割成小块   |
| python-dotenv            | 1.2.2 | 用于从 .env 文件加载环境变量                   |

### 依赖说明

- **langchain_chroma**: 提供 Chroma 向量数据库的 LangChain 集成，用于存储和检索文档向量
- **langchain_community**: 包含通义千问（Tongyi）和 DashScope Embeddings 等第三方服务集成
- **langchain_core**: 提供 Runnable、Prompt 等核心抽象，是构建 RAG 链的基础
- **langchain_text_splitters**: 提供文档切分功能，将长文档分割成适合向量化的文本块
- **python-dotenv**: 管理环境变量，安全存储 API 密钥等敏感信息

### 版本兼容性

所有依赖库的版本已经过测试，可以正常运行。不建议随意更改版本号，否则可能导致兼容性问题。如需升级，建议先在测试环境中验证。

## 项目结构

```txt
langchain_rag_project/
├── chain/                 # RAG 链构建模块
│   └── __init__.py       # 问答链构建和调用
├── config/               # 配置模块
│   └── __init__.py       # 环境变量和模型配置
├── document/             # 文档处理模块
│   └── __init__.py       # 文档加载、切分和向量库管理
├── chroma_db/            # 向量数据库存储目录
├── knowledge.txt         # 知识库文档
├── main.py               # 程序入口
└── requirements.txt      # 项目依赖
```

## 安装步骤

1. 克隆项目到本地

```bash
git clone <repository-url>
cd langchain_rag_project
```

2. 创建虚拟环境（推荐）

### 使用 venv（Python 内置）

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 使用 conda（推荐）

```bash
# 创建新的 conda 环境
conda create -n langchain_rag python=3.9 -y

# 激活环境
# Windows
conda activate langchain_rag
# Linux/Mac
source activate langchain_rag

# 安装依赖
pip install -r requirements.txt
```

3. 安装依赖

```bash
pip install -r requirements.txt
```

## 配置说明

1. 在项目根目录创建 `.env` 文件
2. 配置阿里云 DashScope API 密钥：

```txt
DASHSCOPE_API_KEY=your_api_key_here
```

获取 API 密钥：[阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)

## 使用方法

1. 准备知识库文档

   - 将 TXT 或 PDF 格式的文档放置在项目根目录
   - 默认文档路径为 `./knowledge.txt`
   - 可在 `config/__init__.py` 中修改文档路径配置

2. 运行程序

```bash
python main.py
```

3. 交互式问答
   - 在命令行输入问题
   - 系统将基于知识库文档生成回答
   - 输入 `exit` 退出程序

## 配置参数

在 `config/__init__.py` 中可以调整以下参数：

- `chunk_size`: 文档切分块大小（默认：500）
- `chunk_overlap`: 文档切分重叠大小（默认：50）
- `retrieval_k`: 检索返回的相关文档数量（默认：3）
- `chroma_path`: 向量数据库存储路径（默认：./chroma_db）
- `doc_path`: 知识库文档路径（默认：./knowledge.txt）

## 工作流程

1. **初始化配置**

   - 加载环境变量
   - 初始化嵌入模型和大语言模型

2. **文档处理**

   - 加载知识库文档
   - 将文档切分为小块
   - 使用嵌入模型将文本转换为向量
   - 存储到 Chroma 向量数据库

3. **构建问答链**

   - 创建检索器
   - 配置提示模板
   - 构建 RAG 处理链

4. **问答交互**
   - 接收用户问题
   - 从向量库检索相关文档
   - 基于检索到的上下文生成回答

## 文档更新机制

系统会自动检测文档变更：

- 首次运行时创建新的向量库
- 检测到文档修改时间变更时自动重建向量库
- 文档未变更时直接加载已有向量库

## 常见问题

**Q: 如何更换大语言模型？**
A: 在 `config/__init__.py` 中修改 `init_llm()` 函数，替换为其他 LangChain 支持的 LLM。

**Q: 如何支持更多文档格式？**
A: 在 `document/__init__.py` 的 `load_document()` 函数中添加对应的文档加载器。

**Q: 向量库占用空间过大怎么办？**
A: 可以调整 `chunk_size` 参数或定期清理 `chroma_db` 目录。

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题，请通过 Issue 联系。
