import os
from langchain.chat_models import init_chat_model
from langchain_community.chat_models import ChatTongyi
from langchain_openai import ChatOpenAI

# 模型包管理器
# 1.创建模型客户端，访问基于 openai 规范的一类模型
# api_key 模型key  model:模型名称 base_url:模型链接的基础地址
# model = ChatOpenAI(api_key=os.getenv("DASHSCOPE_API_KEY"),
#                    model="qwen3-max",
#                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")


# 2.其它方式，不是openAI 兼容的模型，查看源码：ctrl + 鼠标左击
# model = init_chat_model(model="deepseek-chat",model_provider="deepseek")

# 3. 基于某个平台模型
model = ChatTongyi()

# 构建提示词
prompt = "你是谁"
result = model.invoke(prompt)

# 获取打印结果
print(result)
print(result.content)