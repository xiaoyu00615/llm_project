# 本地向量化
from ollama import Client
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 测试文本
test_text = ("自然语言处理（NLP），作为计算机科学、人工智能与语言学的交融之地，致力于赋予计算机解析和处理人类语言的能力。"
        "在这个领域，机器学习发挥着至关重要的作用。利用多样的算法，机器得以分析、领会乃至创造我们所理解的语言。"
        "从机器翻译到情感分析，从自动摘要到实体识别，NLP的应用已遍布各个领域。随着深度学习技术的飞速进步，"
        "NLP的精确度与效能均实现了巨大飞跃。如今，部分尖端的NLP系统甚至能够处理复杂的语言理解任务，"
        "如问答系统、语音识别和对话系统等。NLP的研究推进不仅优化了人机交流，也对提升机器的自主性和智能水平起到了关键作用。")

# 分割文本
splitter = RecursiveCharacterTextSplitter(
        chunk_size=50, # 分割的文本块大小
        chunk_overlap=5, # 重叠长度，重叠长度窗口大小
        separators=["\n\n","\n","。","，"]
)
chunks = splitter.split_text(test_text)

# 创建客户端实例 11434默认端口
client = Client(host="http://127.0.0.1:11434")

# 向量化
def get_embedding(text,model_name="bge-m3"):
    # 获取嵌入向量
    response = client.embeddings(model_name, text,)
    embedding = response["embedding"]
    return embedding

# 向量化所有的文本块
def get_all_embedding(texts):
    embeddings = []
    for text in texts:
        embedding = get_embedding(text)
        embeddings.append(embedding)
    return embeddings

vector = get_all_embedding(chunks)

print(vector)
print(len(vector))
print(len(vector[0]))