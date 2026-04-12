import os


from openai import OpenAI
import gradio as gr

# client = OpenAI(
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
#     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
# )
# completion = client.chat.completions.create(
#     model="qwen3-max",
#     messages=[
#         {
#             "role": "user",
#             "content": "请将下面这段文字翻译成英文。\n\n我叫张三，我今年18岁。"
#         }
#     ]
# )
# print(completion.choices[0].message.content)

def call_mml(messages):
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    completion = client.chat.completions.create(
        model="qwen3-max",
        messages=[{"role": "user", "content": messages}]
    )
    return completion.choices[0].message.content


gradio_client = gr.Interface(
    fn= call_mml,
    inputs="text",
    outputs="textarea",
    title="AI问答助手",
    description="请输入问题，点击提交按钮，获取答案。",
)

gradio_client.launch()




