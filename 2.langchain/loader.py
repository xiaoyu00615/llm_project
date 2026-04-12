from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# word 文档加载
def load_docx(path):
    loader = Docx2txtLoader(path)
    return loader.load()


# 拿到文档内容
content_text = load_docx("./data/人事管理流程.docx")

# 分割器
splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, # 分割的文本块大小
        chunk_overlap=10, # 重叠长度，重叠长度窗口大小
        separators=["\n\n","\n","。","，"]
)
# 分块内容
chunks = splitter.split_documents(content_text)
print("文档分块：",len(chunks),chunks)









