from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def build_rag_chain(llm, vector_store, retrieval_k=3):
    """构建RAG问答链，添加异常处理"""
    try:
        # 构建检索器
        retriever = vector_store.as_retriever(search_kwargs={"k": retrieval_k})
        
        # 构建提示模板
        prompt = ChatPromptTemplate.from_template("""
根据以下上下文回答问题：
{context}

问题：{question}
""")
        
        # 构建RAG链
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        print("RAG问答链构建成功")
        return rag_chain
    except Exception as e:
        raise RuntimeError(f"RAG链构建失败: {str(e)}") from e

def invoke_rag_chain(rag_chain, question):
    """调用问答链，处理调用异常"""
    try:
        if not question or question.strip() == "":
            raise ValueError("问题不能为空")
        answer = rag_chain.invoke(question.strip())
        return answer
    except Exception as e:
        raise RuntimeError(f"问答链调用失败: {str(e)}") from e