from ollama import Client
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb
from models import *



# 文档加载
def load_doc(path):
    with open(path,"r",encoding="utf-8") as f:
        content = f.read()
        # print(f"全部文字数：{len(content)}") # 20899
    return content


# 加载切割器
splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, # 分割的文本块大小
        chunk_overlap=10, # 重叠长度，重叠长度窗口大小
        separators=["\n\n","\n","。","，"]
)
# 切割文档（分块）
chunks = splitter.split_text(load_doc("../data/deepseek百度百科.txt"))
# print("文档分块：",len(chunks),chunks) # 156 [ , , ]


# 向量数据库操作类
class MyVectorDBConnector:
    # 初始化，传染集合，向量化函数名
    def __init__(self, collection_name):
        # 向量化ollama 端口
        self.client = Client(host="http://127.0.0.1:11434")

        # 数据保存在内存
        # chroma_client = chromadb.Client(Settigs(allow_reset= True))

        # 存储到本地文件，持久化
        chroma_client = chromadb.PersistentClient(path="../verctor_data")

        # 擦除数据
        # chroma_client.reset()

        # 创建一个 collection
        self.collection = chroma_client.get_or_create_collection(name=collection_name,
                                              # 默认相似度计算方法
                                                                 metadata={"hnsw:space": "l2"})

    # 向量化
    def __get_embeddings(self,texts,model_name="bge-m3"):
        embeddings = self.client.embeddings(model_name, texts,)
        return embeddings["embedding"]

    # 批量化操作
    def __get_embeddings_batch(self,text_blocks,model_name="bge-m3"):
        all_embeddings = []
        # 遍历全部文本块，进行向量化
        for text in text_blocks:
            embedding = self.__get_embeddings(text,model_name)
            all_embeddings.append(embedding)
        return all_embeddings


    # 添加文档与向量化
    def add_document(self,document):
        ''' 向 collection 中添加文档与向量'''
        embeddings = self.__get_embeddings_batch(document)

        self.collection.add(
            embeddings=embeddings, # 向量化数值
            documents=document, # 文档原文
            ids=[f"id{i}" for i in range(len(document))]
        )
        print("self.collection.count():",self.collection.count())


    # 检索向量数据库
    def search(self,query,top_k=5):
        ''' 检索向量数据库
            query 是用户的查询，
            top_k 指查询出 top_k 个相似高的记录
        '''
        results = self.collection.query(
            query_embeddings=self.__get_embeddings(query),
            n_results=top_k
        )

        return results


    # 查询存储在向量数据库的数据
    def get(self,count):
        result = self.collection.get(include=["documents","embeddings","metadatas"],limit=count)
        return  result


# 创建一个向量数据库对象
vector_db = MyVectorDBConnector("demo")

# 将切分文档存入数据库
vector_db.add_document(chunks)

# 查看向量数据库中的数据（测试查看）
vectordb_data = vector_db.get(1)

# 开始检索
user_query = "deepseek相继发布了哪些模型"
results = vector_db.search(user_query,5)
print(results)

print("==="*20)
for i in results["documents"][0]:
    print(i+"\n----\n")

# 相关文档
contents = "\n".join(results["documents"][0])


# llm
prompt = f"""
你是一个问答机器人。
你的任务是根据下述给定的已知信息回答用户问题。
确保你的回复完全依据下述已知信息。不要编造答案。
如果下述已知信息不足以回答用户的问题，请直接回复"我无法回答您的问题"。

已知信息：
{contents}

--------------
用户问：
{user_query}

请用中文回答用户问题
"""

print(prompt)
print("-" * 100)

def get_completion(prompt_text, model=ALI_TONGYI3_MAX_MODEL):
    """ 封装openai接口 """
    messages = [{"role":"user","content":prompt_text}]
    client = get_normal_client()
    response = client.chat.completions.create(
        model = model,
        messages=messages,
        temperature=0, # 模型输出的随机性，0 表示随机性最小
    )
    return response.choices[0].message.content

responses = get_completion(prompt)
print(responses)
