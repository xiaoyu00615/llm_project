import re
from langchain_text_splitters import RecursiveCharacterTextSplitter



test_text = ("自然语言处理（NLP），作为计算机科学、人工智能与语言学的交融之地，致力于赋予计算机解析和处理人类语言的能力。"
        "在这个领域，机器学习发挥着至关重要的作用。利用多样的算法，机器得以分析、领会乃至创造我们所理解的语言。"
        "从机器翻译到情感分析，从自动摘要到实体识别，NLP的应用已遍布各个领域。随着深度学习技术的飞速进步，"
        "NLP的精确度与效能均实现了巨大飞跃。如今，部分尖端的NLP系统甚至能够处理复杂的语言理解任务，"
        "如问答系统、语音识别和对话系统等。NLP的研究推进不仅优化了人机交流，也对提升机器的自主性和智能水平起到了关键作用。")

# 1.分割固定长度的文本块
# def split_text_char_count(text, char_count=100):
#     return [text[i:i+char_count] for i in range(0, len(text), char_count)]
#
# chunks = split_text_char_count(test_text,50)
# print(len(chunks))


# 2.固定字符结合滑动窗口
# def sliding_window_chunk(text, chunk_size=100, window_size=5):
#     return [text[i: i+chunk_size] for i in range(0, len(text) , chunk_size-window_size)]
#
# chunks = sliding_window_chunk(test_text, 50, 5)
# print(len(chunks),chunks)

# 3.按照句子切分
# sentences = re.split(r'[。！？]', test_text)
# print(len(sentences),sentences)

# 4.递归方法
# 分割器
splitter = RecursiveCharacterTextSplitter(
        chunk_size=50, # 分割的文本块大小
        chunk_overlap=5, # 重叠长度，重叠长度窗口大小
        separators=["\n\n","\n","。","，"]
)

# 进行切分
chunks = splitter.split_text(test_text)
# print(len(chunks),chunks)

# for i,chunk in enumerate(chunks):
#     print(f"块{i + 1} - 长度：{len(chunk)}，内容：{chunk}")
