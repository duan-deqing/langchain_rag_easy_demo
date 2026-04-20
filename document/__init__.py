import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_chroma import Chroma

# ======================
# 配置（可外部传入）
# ======================
DOC_PATH = "./knowledge.txt"
CHROMA_PATH = "./chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ======================
# 1. 获取文件修改时间
# ======================
def get_file_modify_time(file_path):
    try:
        return os.path.getmtime(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"文档不存在：{file_path}")

# ======================
# 2. 检查是否需要重建向量库
# ======================
def check_vector_db_need_update():
    # 向量库不存在 → 需要创建
    if not os.path.exists(CHROMA_PATH):
        print("✅ 首次运行：创建新向量库")
        return True

    # 无时间标记 → 需要重建
    flag_file = os.path.join(CHROMA_PATH, "doc_modify_time.txt")
    if not os.path.exists(flag_file):
        print("✅ 检测到标记文件缺失：重建向量库")
        return True

    # 对比修改时间
    doc_time = get_file_modify_time(DOC_PATH)
    with open(flag_file, "r", encoding="utf-8") as f:
        saved_time = float(f.read().strip())

    if doc_time > saved_time:
        print("✅ 文档已更新：自动重建向量库")
        return True

    print("✅ 向量库已是最新，直接加载")
    return False

def load_document(doc_path):
    """加载文档，支持txt/pdf，处理文件不存在/编码异常"""
    try:
        if doc_path.endswith(".txt"):
            loader = TextLoader(doc_path, encoding="utf-8")
        elif doc_path.endswith(".pdf"):
            loader = PyPDFLoader(doc_path)
        else:
            raise ValueError(f"不支持的文件格式: {doc_path}")
        
        docs = loader.load()
        if not docs:
            raise ValueError("文档内容为空")
        print(f"文档加载成功，总页数: {len(docs)}")
        return docs
    except FileNotFoundError:
        raise FileNotFoundError(f"文档文件不存在: {doc_path}")
    except Exception as e:
        raise RuntimeError(f"文档加载失败: {str(e)}") from e

def split_documents(docs, chunk_size=500, chunk_overlap=50):
    """切分文档，处理切分异常"""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            raise ValueError("文档切分后无内容")
        print(f"文档切分成功，切分后块数: {len(chunks)}")
        print(f"第一个块内容预览: {chunks[0].page_content[:100]}")
        return chunks
    except Exception as e:
        raise RuntimeError(f"文档切分失败: {str(e)}") from e

# ======================
# 5. 创建向量库（新版 + 记录时间）
# ======================
def create_vector_store(chunks, embedding):
    """创建向量库，处理向量存储异常"""
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory=CHROMA_PATH
        )
        print(f"向量库创建成功，已保存到: {CHROMA_PATH}")
        
        # 记录文档修改时间
        doc_time = get_file_modify_time(DOC_PATH)
        with open(os.path.join(CHROMA_PATH, "doc_modify_time.txt"), "w") as f:
            f.write(str(doc_time))
        
        return vector_store
    except Exception as e:
        raise RuntimeError(f"向量库创建失败: {str(e)}") from e

# ======================
# 6. 加载已有向量库（新版写法）
# ======================
def load_vector_store(embedding):
    """加载本地向量库，处理加载异常"""
    try:
        vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embedding
        )
        print("向量库加载成功")
        return vector_store
    except Exception as e:
        raise RuntimeError(f"向量库加载失败: {str(e)}") from e

# ======================
# 7. 智能入口：自动判断创建 or 加载
# ======================
def get_vector_store(embedding):
    if check_vector_db_need_update():
        docs = load_document(DOC_PATH)
        chunks = split_documents(docs)
        return create_vector_store(chunks, embedding)
    else:
        return load_vector_store(embedding)