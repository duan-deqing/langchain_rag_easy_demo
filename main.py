import sys
from config import init_config
from document import get_vector_store
from chain import build_rag_chain, invoke_rag_chain

def main():
    """主程序入口，统一异常处理"""
    try:
        # 1. 初始化配置
        print("===== 初始化配置 =====")
        config = init_config()
        
        # 2. 文档处理
        # ======================
        # 智能获取向量库
        # ======================
        print("\n===== 处理文档 =====")
        vector_store = get_vector_store(config["embedding"])
        
        # 3. 构建问答链
        print("\n===== 构建问答链 =====")
        rag_chain = build_rag_chain(config["llm"], vector_store, config["retrieval_k"])
        
        # 4. 交互问答
        print("\n===== 开始问答（输入'exit'退出）=====")
        while True:
            try:
                user_input = input("USER：")
                if user_input.strip().lower() == "exit":
                    print("退出程序...")
                    break
                answer = invoke_rag_chain(rag_chain, user_input)
                print("AI：", answer)
            except Exception as e:
                print(f"问答过程出错: {str(e)}")
                continue

    except FileNotFoundError as e:
        print(f"错误: {str(e)}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"错误: {str(e)}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"运行时错误: {str(e)}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断，退出...")
        sys.exit(0)
    except Exception as e:
        print(f"未知错误: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()