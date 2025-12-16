"""
CodeKGC 简化版 - 不依赖 EasyInstruct
支持多种大模型 API：OpenAI、DeepSeek、智谱AI、通义千问等
"""
import os
import json
import openai

# 代理设置（如果不需要代理，请保持注释状态）
# os.environ["https_proxy"] = "http://127.0.0.1:7890/"


def codekgc(
    config_path: str = 'config.json',
    input_text: str = None,
    return_prompt: bool = False,
    verbose: bool = True,
    config_overrides: dict = None,
):
    """
    使用大模型 API 进行知识图谱构建
    支持：OpenAI、DeepSeek、智谱AI、通义千问等兼容 OpenAI API 的服务
    """
    # 读取配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    if config_overrides:
        for key, value in config_overrides.items():
            if value is not None:
                config[key] = value
    
    schema_path = config["schema_path"]
    ICL_path = config["ICL_path"]
    example_path = config["example_path"]
    api_key = config.get("api_key") or config.get("openai_key", "")  # 兼容旧配置
    engine = config["engine"]
    temperature = config.get("temperature", 0.5)
    max_tokens = config.get("max_tokens", 512)
    n = config.get("n", 1)
    
    # 获取服务商配置（默认为 openai）
    provider = config.get("provider", "openai").lower()
    
    # 根据服务商设置 API 配置
    api_base = None
    if provider == "deepseek":
        # DeepSeek API 配置
        api_base = "https://api.deepseek.com"
        print("使用 DeepSeek API")
    elif provider == "zhipu":
        # 智谱AI 配置
        api_base = "https://open.bigmodel.cn/api/paas/v4"
        print("使用智谱AI API")
    elif provider == "qwen":
        # 通义千问 配置
        api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        print("使用通义千问 API")
    else:
        # 默认使用 OpenAI
        print("使用 OpenAI API")
    
    # 兼容新旧版本的 openai 库
    try:
        # 尝试使用新版本 API（v1.0+）
        from openai import OpenAI
        if api_base:
            client = OpenAI(api_key=api_key, base_url=api_base)
        else:
            client = OpenAI(api_key=api_key)
        use_new_api = True
    except ImportError:
        # 使用旧版本 API（v0.x）
        openai.api_key = api_key
        if api_base:
            openai.api_base = api_base
        use_new_api = False
    
    # 读取 schema prompt
    with open(schema_path, 'r', encoding='utf-8') as f:
        schema_prompt = f.read()
    
    # 读取 ICL prompt
    with open(ICL_path, 'r', encoding='utf-8') as f:
        ICL_prompt = f.read()
    
    if input_text is not None:
        text = input_text.strip()
    else:
        # 读取测试示例
        with open(example_path, 'r', encoding='utf-8') as f:
            item = json.load(f)
        text = item['text']
    
    if not text:
        raise ValueError("待抽取的文本不能为空")
    
    # 构建 prompt
    text = '\n""" ' + text + ' """'
    
    # 添加明确的指令，告诉模型要做什么
    instruction = """请根据以下代码结构和示例，从给定的文本中抽取关系三元组。
请按照示例的格式，生成 Extract 对象，包含从文本中抽取的所有关系三元组。
只输出代码，不要输出其他解释或分析。\n\n"""
    
    prompt = instruction + schema_prompt + '\n' + ICL_prompt + text + '\n# 请为上面的文本生成 extract 对象：\nextract = Extract(['
    
    if verbose:
        print("=" * 50)
        print("生成的 Prompt:")
        print("=" * 50)
        print(prompt)
        print("=" * 50)
        print(f"\n正在调用 {provider.upper()} API...\n")
    
    try:
        # 判断使用 Chat API 还是 Completion API
        use_chat_api = (
            engine.startswith("gpt-3.5") or 
            engine.startswith("gpt-4") or 
            engine.startswith("deepseek") or
            engine.startswith("glm") or
            engine.startswith("qwen")
        )
        
        if use_new_api:
            # 使用新版本 API（v1.0+）
            if use_chat_api:
                response = client.chat.completions.create(
                    model=engine,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n
                )
                result = response.choices[0].message.content.strip()
            else:
                response = client.completions.create(
                    model=engine,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n
                )
                result = response.choices[0].text.strip()
        else:
            # 使用旧版本 API（v0.x）
            if use_chat_api:
                response = openai.ChatCompletion.create(
                    model=engine,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n
                )
                result = response.choices[0].message.content.strip()
            else:
                response = openai.Completion.create(
                    engine=engine,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n
                )
                result = response.choices[0].text.strip()
        
        if verbose:
            print("=" * 50)
            print("抽取结果:")
            print("=" * 50)
            print(result)
            print("=" * 50)
        
        if return_prompt:
            return prompt, result
        return result
        
    except Exception as e:
        print(f"错误: {str(e)}")
        print("\n可能的原因:")
        print("1. API Key 无效或未设置")
        print("2. 网络连接问题")
        print("3. 模型名称不正确")
        print("4. API 配额不足")
        raise


if __name__ == "__main__":
    codekgc()

