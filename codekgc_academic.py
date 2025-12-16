"""
CodeKGC 学术文献版 - 专门用于学术论文知识抽取
支持中文学术文献的关系抽取
"""
import os
import json
import openai

# 代理设置（如果不需要代理，请保持注释状态）
# os.environ["https_proxy"] = "http://127.0.0.1:7890/"


def codekgc(config_path: str = 'config_academic.json'):
    """
    使用大模型 API 进行学术文献知识图谱构建
    专门针对学术论文中的技术、方法、概念等关系抽取
    """
    # 读取配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    schema_path = config["schema_path"]
    ICL_path = config["ICL_path"]
    example_path = config["example_path"]
    api_key = config.get("api_key") or config.get("openai_key", "")
    engine = config["engine"]
    temperature = config.get("temperature", 0.3)  # 学术抽取用较低温度
    max_tokens = config.get("max_tokens", 1024)  # 学术文本可能较长
    n = config.get("n", 1)
    
    # 获取服务商配置（默认为 openai）
    provider = config.get("provider", "openai").lower()
    
    # 根据服务商设置 API 配置
    api_base = None
    if provider == "deepseek":
        api_base = "https://api.deepseek.com"
        print("使用 DeepSeek API")
    elif provider == "zhipu":
        api_base = "https://open.bigmodel.cn/api/paas/v4"
        print("使用智谱AI API")
    elif provider == "qwen":
        api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        print("使用通义千问 API")
    else:
        print("使用 OpenAI API")
    
    # 兼容新旧版本的 openai 库
    try:
        from openai import OpenAI
        if api_base:
            client = OpenAI(api_key=api_key, base_url=api_base)
        else:
            client = OpenAI(api_key=api_key)
        use_new_api = True
    except ImportError:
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
    
    # 读取测试示例
    with open(example_path, 'r', encoding='utf-8') as f:
        item = json.load(f)
    
    # 构建 prompt
    text = item['text']
    text = '\n""" ' + text + ' """'
    
    # 添加明确的指令
    instruction = """请根据以下代码结构和示例，从给定的学术文献文本中抽取关系三元组。
重点关注：技术、方法、概念、领域、系统、模型、算法之间的关系。
请按照示例的格式，生成 Extract 对象，包含从文本中抽取的所有关系三元组。
只输出代码，不要输出其他解释、分析或注释。\n\n"""
    
    prompt = instruction + schema_prompt + '\n' + ICL_prompt + text + '\n# 请为上面的文本生成 extract 对象：\nextract = Extract(['
    
    print("=" * 50)
    print("输入文本:")
    print("=" * 50)
    print(item['text'])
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
        
        # 清理输出（移除可能的 markdown 代码块标记）
        if result.startswith("```python"):
            result = result.replace("```python", "").replace("```", "").strip()
        elif result.startswith("```"):
            result = result.replace("```", "").strip()
        
        print("=" * 50)
        print("抽取结果:")
        print("=" * 50)
        print(result)
        print("=" * 50)
        
        # 尝试解析结果
        try:
            # 提取 extract 对象
            if "extract = Extract([" in result:
                extract_code = result.split("extract = Extract([")[1].split("])")[0]
                print("\n解析出的三元组:")
                print(extract_code)
        except:
            pass
        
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

