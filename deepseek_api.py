"""
DeepSeek API 集成模块
- 文本翻译（中英互译）
- 口播风格重写
- 长文本智能分段
"""

import os
import json
import requests
import logging
from typing import Optional, List, Dict
from pathlib import Path

logger = logging.getLogger(__name__)

# 加载 .env 文件
def load_env_file():
    """从 .env 文件加载环境变量"""
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip()
                    if key and value and key not in os.environ:
                        os.environ[key] = value

load_env_file()

# DeepSeek API 配置
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

# 分段参数 - 根据生成模式动态调整
# 中文语速约 4-5 字/秒（口播较快）
# 实测：90 字 ≈ 18s，120 字 ≈ 24s，136 字 ≈ 28s

# 首尾帧模式（严格）：需要精确对齐，时长 ≤25s
MAX_CHINESE_CHARS_STRICT = 100   # 约 20-24 秒（保守估计）
MAX_ENGLISH_WORDS_STRICT = 70    # 约 20-24 秒
MAX_DURATION_STRICT = 25         # 严格上限

# 仅首帧模式（宽松）：只需对齐首帧，时长 ≤30s
# 注意：含英文/数字的文本会增加朗读时间，需保守估计
MAX_CHINESE_CHARS_RELAXED = 120  # 约 24-28 秒（考虑英文/数字）
MAX_ENGLISH_WORDS_RELAXED = 85   # 约 24-28 秒
MAX_DURATION_RELAXED = 30        # 宽松上限

# 默认使用宽松模式（仅首帧拼接）
MAX_CHINESE_CHARS = MAX_CHINESE_CHARS_RELAXED
MAX_ENGLISH_WORDS = MAX_ENGLISH_WORDS_RELAXED
TARGET_DURATION = 25     # 目标时长（秒）
MAX_DURATION = 30        # 最大时长（秒）


def call_deepseek(prompt: str, system_prompt: str = None, temperature: float = 0.7) -> str:
    """
    调用 DeepSeek API
    
    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词
        temperature: 温度参数
    
    Returns:
        API 响应文本
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError("DEEPSEEK_API_KEY 环境变量未设置")
    
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": "deepseek-chat",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4096
    }
    
    response = requests.post(
        DEEPSEEK_API_URL,
        headers=headers,
        json=payload,
        timeout=60
    )
    
    if response.status_code != 200:
        raise Exception(f"DeepSeek API 调用失败: {response.status_code} - {response.text}")
    
    result = response.json()
    return result["choices"][0]["message"]["content"]


def translate_and_rewrite(text: str, source_lang: str = "auto", target_lang: str = "both") -> Dict:
    """
    翻译并重写为口播风格
    
    Args:
        text: 原始文本
        source_lang: 源语言 ("chinese", "english", "auto")
        target_lang: 目标语言 ("chinese", "english", "both")
    
    Returns:
        {
            "original": 原文,
            "chinese": 口播风格中文,
            "english": 口播风格英文
        }
    """
    system_prompt = """你是一个专业的口播文案撰写专家和翻译专家。
你的任务是将用户提供的文本改写成适合视频口播的风格，并提供中英双语版本。

口播风格要求：
1. 语言自然流畅，像在和朋友聊天
2. 句子简短有力，避免长句
3. 适当使用口语化表达
4. 保持原文的核心信息和情感"""

    prompt = f"""请将以下文本改写成口播风格，并提供中英双语版本。

原文：
{text}

请以 JSON 格式输出：
{{
    "chinese": "口播风格的中文版本",
    "english": "口播风格的英文版本"
}}

只输出 JSON，不要其他内容。"""

    try:
        response = call_deepseek(prompt, system_prompt, temperature=0.7)
        # 解析 JSON
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        
        result = json.loads(response.strip())
        result["original"] = text
        return result
    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败: {e}, 响应: {response}")
        raise Exception(f"DeepSeek 响应解析失败: {e}")


def count_chinese_chars(text: str) -> int:
    """统计中文字符数量"""
    return sum(1 for c in text if '\u4e00' <= c <= '\u9fff')


def shorten_text(text: str, target_chars: int, language: str = "chinese") -> str:
    """
    使用 DeepSeek 缩短文本，保持核心意思不变
    
    用于处理超时段落：在保持核心意思的前提下缩短文本长度
    
    Args:
        text: 原始文本
        target_chars: 目标汉字数（或英文词数）
        language: 语言
    
    Returns:
        缩短后的文本
    """
    current_chars = count_chinese_chars(text) if language == "chinese" else len(text.split())
    
    # 计算需要缩短的比例
    reduction_ratio = (current_chars - target_chars) / current_chars
    
    system_prompt = """你是一个专业的文案编辑。你的任务是**轻微**缩短文本，尽量保留原文内容。

核心原则：
1. 只删除最冗余的部分，保留 90% 以上的原文信息
2. 优先删除：语气词、重复表达、过度修饰
3. 不要改写句子结构，只做删减
4. 保持口播风格和语气
5. 字数必须接近目标值（±5字以内）"""

    prompt = f"""请将以下文本**轻微缩短**到约 {target_chars} 个汉字。

原文（{current_chars} 汉字）：
{text}

目标：{target_chars} 汉字（只需缩短约 {current_chars - target_chars} 字，约 {int(reduction_ratio * 100)}%）

要求：
- 只删除冗余词语，不要大幅改写
- 保留所有核心卖点和关键信息
- 字数必须在 {target_chars - 5} 到 {target_chars + 5} 之间

只输出缩短后的文本，不要其他内容。"""

    try:
        response = call_deepseek(prompt, system_prompt, temperature=0.2)
        shortened = response.strip()
        # 移除可能的引号包裹
        if shortened.startswith('"') and shortened.endswith('"'):
            shortened = shortened[1:-1]
        if shortened.startswith('"') and shortened.endswith('"'):
            shortened = shortened[1:-1]
        return shortened
    except Exception as e:
        logger.error(f"文本缩短失败: {e}")
        return text  # 失败时返回原文


def estimate_duration(text: str, language: str = "chinese") -> float:
    """
    估算文本的 TTS 音频时长（保守估计，偏高 10-15%）
    
    基于实测数据校准：
    - 中文字符：约 0.22 秒/字（实测偏高）
    - 英文单词：约 0.5 秒/词（英文读得慢）
    - 数字：约 0.4 秒/数字串
    - 标点停顿：约 0.2 秒
    
    Args:
        text: 文本
        language: 语言
    
    Returns:
        估算时长（秒）
    """
    import re
    
    duration = 0.0
    
    # 根据语言使用不同的估算参数（基于 59 个实测样本校准 2026-01-04）
    # 使用"单位"概念：中文1字=1单位，英文1词=1单位，数字=0.3单位
    # 平衡策略：P75 + 10%，约 85% 样本估算 >= 实际，剩余靠重试机制
    
    # 统计单位数
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    english_words = len(re.findall(r'[a-zA-Z]+', text))
    numbers = len(re.findall(r'\d+', text))
    
    if language == "english":
        # 英文：P75=0.293, P75+10%=0.322
        units = english_words + numbers * 0.3
        rate = 0.32  # 秒/单位
    else:
        # 中文：P75=0.205, P75+10%=0.226
        units = chinese_chars + english_words * 0.5 + numbers * 0.3
        rate = 0.23  # 秒/单位
    
    duration = units * rate
    
    # 最小时长 2 秒
    duration = max(duration, 2.0)
    
    return duration


def split_by_punctuation(text: str, max_chars: int = 120, language: str = "chinese", max_duration: float = 28.0) -> List[Dict]:
    """
    基于标点符号的本地分段算法（不依赖 DeepSeek）
    
    分割优先级：
    1. 句号、问号、感叹号（句子结束）
    2. 分号、冒号
    3. 逗号、顿号（短语边界）
    4. 双引号边界
    
    Args:
        text: 长文本
        max_chars: 每段最大汉字数（默认 120）
        language: 语言
        max_duration: 每段最大估算时长（秒，默认 28s，留 2s 余量）
    
    Returns:
        [{"id": 1, "text": "...", "char_count": 80, "est_duration": 22.5}, ...]
    """
    import re
    
    # 预处理：移除多余空白，但保留换行作为分段提示
    text = re.sub(r'[ \t]+', ' ', text.strip())
    # 预处理：将连续引号替换为单个空格（如 "" → " "）
    text = re.sub(r'[""]{2,}', ' ', text)
    text = re.sub(r'[""][""]+', ' ', text)
    
    # 定义分隔符优先级（从高到低）
    # 优先在句子结束处分割，其次是逗号等
    if language == "chinese":
        # 中文分隔符
        high_priority = r'([。！？])'      # 句子结束
        mid_priority = r'([；：])'          # 分号冒号
        low_priority = r'([，、])'          # 逗号顿号
        quote_pattern = r'[""「」『』]'     # 引号
        count_func = count_chinese_chars
    else:
        # 英文分隔符：排除数字中的小数点（如 3.0, USB3.0）
        # 使用负向后瞻确保点号前不是数字
        high_priority = r'(?<![0-9])([.!?])(?![0-9])'
        mid_priority = r'([;:])'
        low_priority = r'([,])'
        quote_pattern = r'["\']'
        count_func = lambda t: len(t.split())
    
    def split_with_delimiter(text: str, pattern: str) -> List[str]:
        """按分隔符拆分，保留分隔符"""
        parts = re.split(pattern, text)
        result = []
        for i in range(0, len(parts), 2):
            segment = parts[i]
            if i + 1 < len(parts):
                segment += parts[i + 1]
            segment = segment.strip()
            if segment:
                result.append(segment)
        return result
    
    def clean_quote_boundary(text: str) -> str:
        """清理文本中的连续引号（直接删除，不替换为空格）"""
        # 删除连续的中文引号（如 ""、""、""）
        text = re.sub(r'[""]+[""]+', '', text)
        # 删除连续的英文引号
        text = re.sub(r'["\']{2,}', '', text)
        return text.strip()
    
    def merge_segments(segments: List[str], max_chars: int) -> List[str]:
        """贪心合并小段落，同时考虑字数和估算时长"""
        result = []
        current = ""
        
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            
            # 英文需要用空格连接，中文直接连接
            if language == "english" and current:
                test = current + " " + seg
            else:
                test = current + seg if current else seg
            
            test = clean_quote_boundary(test)
            test_chars = count_func(test)
            test_duration = estimate_duration(test, language)
            
            # 同时检查字数和估算时长
            if test_chars <= max_chars and test_duration <= max_duration:
                current = test
            else:
                if current.strip():
                    result.append(current.strip())
                # 如果单个段落就超过上限，需要进一步拆分
                seg_chars = count_func(seg)
                seg_duration = estimate_duration(seg, language)
                if seg_chars > max_chars or seg_duration > max_duration:
                    result.append(seg.strip())
                    current = ""
                else:
                    current = seg
        
        if current.strip():
            result.append(current.strip())
        
        return result
    
    # 第一步：按换行和双引号边界预分割
    # 对于英文，将换行符替换为空格（保持段落连续）
    if language == "english":
        # 英文：换行符替换为空格，然后作为一个整体处理
        text = re.sub(r'\n+', ' ', text)
        pre_segments = [text.strip()]
    else:
        # 中文：按换行分割
        lines = text.split('\n')
        pre_segments = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            pre_segments.append(line)
    
    # 第二步：按高优先级分隔符拆分
    segments = []
    for seg in pre_segments:
        parts = split_with_delimiter(seg, high_priority)
        segments.extend(parts)
    
    # 第三步：合并小段落
    merged = merge_segments(segments, max_chars)
    
    def is_over_limit(seg: str) -> bool:
        """检查是否超过字数或时长限制"""
        return count_func(seg) > max_chars or estimate_duration(seg, language) > max_duration
    
    # 第四步：检查是否有超长段落，用中优先级分隔符再拆
    final_segments = []
    for seg in merged:
        if is_over_limit(seg):
            # 用分号冒号拆分
            parts = split_with_delimiter(seg, mid_priority)
            sub_merged = merge_segments(parts, max_chars)
            
            # 如果还有超长的，用逗号拆分
            for sub_seg in sub_merged:
                if is_over_limit(sub_seg):
                    parts2 = split_with_delimiter(sub_seg, low_priority)
                    sub_merged2 = merge_segments(parts2, max_chars)
                    final_segments.extend(sub_merged2)
                else:
                    final_segments.append(sub_seg)
        else:
            final_segments.append(seg)
    
    # 最后一步：合并过短的尾段（少于 50 字且估算时长 < 12s）
    # 提高阈值以减少短段落数量
    if len(final_segments) >= 2:
        last_seg = final_segments[-1]
        prev_seg = final_segments[-2]
        last_chars = count_func(last_seg)
        last_duration = estimate_duration(last_seg, language)
        if last_chars < 50 and last_duration < 12:
            # 尝试合并到前一段
            if language == "english":
                merged_seg = prev_seg + " " + last_seg
            else:
                merged_seg = prev_seg + last_seg
            if not is_over_limit(merged_seg):
                final_segments[-2] = merged_seg
                final_segments.pop()
    
    # 构建返回结果
    result = []
    for i, seg in enumerate(final_segments, 1):
        # 清理文本：移除开头的连续引号（如 ""）
        cleaned_seg = re.sub(r'^[""「」『』]+', '', seg).strip()
        # 移除末尾的连续引号
        cleaned_seg = re.sub(r'[""「」『』]+$', '', cleaned_seg).strip()
        
        if not cleaned_seg:
            continue
            
        char_count = count_func(cleaned_seg)
        est_duration = estimate_duration(cleaned_seg, language)
        result.append({
            "id": i,
            "text": cleaned_seg,
            "char_count": char_count,
            "est_duration": round(est_duration, 1)
        })
    
    # 重新编号
    for i, seg in enumerate(result, 1):
        seg["id"] = i
    
    return result


def split_long_segment(text: str, max_chars: int, language: str) -> List[str]:
    """
    将超长段落在句子边界处拆分
    
    Args:
        text: 超长段落文本
        max_chars: 最大字符/词数
        language: 语言
    
    Returns:
        拆分后的文本列表
    """
    import re
    
    if language == "chinese":
        # 在中文句号、问号、感叹号处拆分
        sentences = re.split(r'([。！？])', text)
        count_func = count_chinese_chars
    else:
        # 在英文句号、问号、感叹号处拆分
        sentences = re.split(r'([.!?])', text)
        count_func = lambda t: len(t.split())
    
    # 重新组合句子（保留标点）
    combined = []
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        if i + 1 < len(sentences):
            sentence += sentences[i + 1]
        if sentence.strip():
            combined.append(sentence)
    
    # 贪心合并，不超过上限
    result = []
    current = ""
    
    for sentence in combined:
        test = current + sentence
        if count_func(test) <= max_chars:
            current = test
        else:
            if current.strip():
                result.append(current.strip())
            current = sentence
    
    if current.strip():
        result.append(current.strip())
    
    return result if result else [text]


def post_process_segments(segments: List[Dict], language: str, max_chars: int) -> List[Dict]:
    """
    后处理分段结果，拆分超长段落
    
    Args:
        segments: 原始分段列表
        language: 语言
        max_chars: 最大字符/词数
    
    Returns:
        处理后的分段列表
    """
    result = []
    new_id = 1
    
    for seg in segments:
        char_count = seg.get("char_count", 0)
        
        if char_count <= max_chars:
            # 不超过上限，直接添加
            seg["id"] = new_id
            result.append(seg)
            new_id += 1
        else:
            # 超过上限，拆分
            logger.warning(f"段落超过上限 ({char_count} > {max_chars})，自动拆分: {seg['text'][:50]}...")
            sub_texts = split_long_segment(seg["text"], max_chars, language)
            
            for sub_text in sub_texts:
                if language == "chinese":
                    sub_count = count_chinese_chars(sub_text)
                else:
                    sub_count = len(sub_text.split())
                
                result.append({
                    "id": new_id,
                    "text": sub_text,
                    "char_count": sub_count
                })
                new_id += 1
    
    return result


def split_script(text: str, language: str = "chinese", max_chars: int = None, mode: str = "relaxed") -> List[Dict]:
    """
    将长文本智能分段
    
    Args:
        text: 长文本
        language: 语言 ("chinese" 或 "english")
        max_chars: 每段最大字符数（可选，会覆盖 mode 设置）
        mode: 分段模式
            - "strict": 严格模式（首尾帧），时长 ≤25s，中文 ≤110 字
            - "relaxed": 宽松模式（仅首帧），时长 ≤30s，中文 ≤140 字（默认）
    
    Returns:
        [
            {"id": 1, "text": "第一段", "char_count": 65},
            {"id": 2, "text": "第二段", "char_count": 68},
            ...
        ]
    """
    # 根据模式选择字数上限
    if max_chars:
        max_limit = max_chars
    elif mode == "strict":
        max_limit = MAX_CHINESE_CHARS_STRICT if language == "chinese" else MAX_ENGLISH_WORDS_STRICT
    else:  # relaxed
        max_limit = MAX_CHINESE_CHARS_RELAXED if language == "chinese" else MAX_ENGLISH_WORDS_RELAXED
    
    if language == "chinese":
        min_limit = max(80, max_limit - 30)  # 最小字数，避免太短
        constraint = f"每段 {min_limit}-{max_limit} 个汉字（不含标点），必须尽量接近 {max_limit} 字"
    else:
        min_limit = max(60, max_limit - 20)
        constraint = f"每段 {min_limit}-{max_limit} 个单词，必须尽量接近 {max_limit} 词"

    system_prompt = """你是一个专业的视频脚本编辑专家。
你的任务是将长文本分割成多个段落，每段用于 TTS 语音合成。

【核心规则 - 必须严格遵守】
1. 每段汉字数量必须严格控制在指定范围内
2. 统计汉字时只计算中文字符，不包括标点、空格、英文、数字
3. 如果某段接近上限，宁可少一点也不要超过

分段原则：
1. 每段必须语义完整，在自然停顿处（句号、问号、感叹号）结束
2. 尽量让每段接近字数上限，但绝不能超过
3. 如果一个完整句子加上后面的句子会超过上限，就在这里断开
4. 不要在句子中间断开
5. 保持原文的逻辑顺序，不要遗漏任何内容"""

    prompt = f"""请将以下文本分割成多个段落，用于视频口播。

【重要】分段要求：
1. {constraint}
2. 【关键】每段汉字数量必须严格控制，绝不能超过上限！
3. 统计时只计算中文字符（不含标点、空格、英文、数字）
4. 每段必须在完整句子处结束（句号、问号、感叹号后）
5. 保持原文顺序，不要遗漏内容
6. 宁可多分几段，也不要让某段超过上限

原文：
{text}

请以 JSON 数组格式输出：
[
    {{"id": 1, "text": "第一段内容"}},
    {{"id": 2, "text": "第二段内容"}}
]

只输出 JSON 数组，不要其他内容。"""

    try:
        response = call_deepseek(prompt, system_prompt, temperature=0.3)
        # 解析 JSON
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        
        segments = json.loads(response.strip())
        
        # 添加字符统计
        for seg in segments:
            if language == "chinese":
                # 统计汉字数量
                seg["char_count"] = sum(1 for c in seg["text"] if '\u4e00' <= c <= '\u9fff')
            else:
                # 统计单词数量
                seg["char_count"] = len(seg["text"].split())
        
        # 后处理：检查并拆分超长段落
        segments = post_process_segments(segments, language, max_limit)
        
        return segments
    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败: {e}, 响应: {response}")
        raise Exception(f"DeepSeek 响应解析失败: {e}")


def split_and_translate(text: str, source_lang: str = "chinese") -> List[Dict]:
    """
    分段并翻译：将长文本分段，同时提供中英双语版本
    
    Args:
        text: 长文本
        source_lang: 源语言 ("chinese" 或 "english")
    
    Returns:
        [
            {"id": 1, "chinese": "中文段落1", "english": "English segment 1"},
            {"id": 2, "chinese": "中文段落2", "english": "English segment 2"},
            ...
        ]
    """
    if source_lang == "chinese":
        max_limit = MAX_CHINESE_CHARS
        constraint = f"每段中文不超过 {max_limit} 个汉字（不含标点）"
    else:
        max_limit = MAX_ENGLISH_WORDS
        constraint = f"每段英文不超过 {max_limit} 个单词"

    system_prompt = """你是一个专业的视频脚本编辑和翻译专家。
你的任务是将长文本分割成多个短段落，并提供中英双语版本。

分段原则：
1. 每段必须语义完整，在自然停顿处结束
2. 每段应该是一个完整的句子或几个紧密相关的句子
3. 中英文版本要语义对应，但可以根据语言习惯调整表达
4. 口播风格：自然、流畅、简洁"""

    prompt = f"""请将以下文本分割成多个短段落，并提供中英双语口播版本。

要求：
1. {constraint}
2. 每段在正常语速下大约 10-20 秒能读完
3. 每段语义完整，在自然停顿处结束
4. 中英文版本语义对应，风格适合口播

原文：
{text}

请以 JSON 数组格式输出：
[
    {{"id": 1, "chinese": "中文段落1", "english": "English segment 1"}},
    {{"id": 2, "chinese": "中文段落2", "english": "English segment 2"}}
]

只输出 JSON 数组，不要其他内容。"""

    try:
        response = call_deepseek(prompt, system_prompt, temperature=0.3)
        # 解析 JSON
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        
        segments = json.loads(response.strip())
        
        # 添加字符统计
        for seg in segments:
            seg["cn_chars"] = sum(1 for c in seg.get("chinese", "") if '\u4e00' <= c <= '\u9fff')
            seg["en_words"] = len(seg.get("english", "").split())
        
        return segments
    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败: {e}, 响应: {response}")
        raise Exception(f"DeepSeek 响应解析失败: {e}")


def resplit_segment(text: str, language: str = "chinese") -> List[Dict]:
    """
    重新拆分过长的段落（当音频超过 25 秒时调用）
    
    Args:
        text: 需要拆分的段落
        language: 语言
    
    Returns:
        拆分后的段落列表
    """
    if language == "chinese":
        max_limit = MAX_CHINESE_CHARS // 2  # 拆成两半
        constraint = f"每段不超过 {max_limit} 个汉字"
    else:
        max_limit = MAX_ENGLISH_WORDS // 2
        constraint = f"每段不超过 {max_limit} 个单词"

    prompt = f"""这段文本太长，请将它拆分成 2 个更短的段落。

要求：
1. {constraint}
2. 每段语义完整
3. 在自然停顿处分割

原文：
{text}

请以 JSON 数组格式输出：
[
    {{"id": 1, "text": "第一部分"}},
    {{"id": 2, "text": "第二部分"}}
]

只输出 JSON 数组。"""

    try:
        response = call_deepseek(prompt, temperature=0.3)
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        
        return json.loads(response.strip())
    except:
        # 如果 API 失败，简单地按标点分割
        if language == "chinese":
            # 找中间的句号或逗号
            mid = len(text) // 2
            for i in range(mid, len(text)):
                if text[i] in '。！？，':
                    return [
                        {"id": 1, "text": text[:i+1]},
                        {"id": 2, "text": text[i+1:]}
                    ]
        return [{"id": 1, "text": text}]  # 无法拆分，返回原文


# 测试函数
if __name__ == "__main__":
    # 测试翻译
    test_text = "家人们！爱玩 Switch2 的注意啦！是不是总为配件乱丢、出门忘带发愁？"
    
    print("=" * 50)
    print("测试翻译和重写")
    print("=" * 50)
    
    try:
        result = translate_and_rewrite(test_text)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"错误: {e}")
    
    print("\n" + "=" * 50)
    print("测试长文本分段")
    print("=" * 50)
    
    long_text = """
    家人们！爱玩 Switch2 的注意啦！是不是总为配件乱丢、出门忘带发愁？
    今天推荐一个超实用的收纳包——Jemdo 家的 Switch2 专用包，专为游戏党设计！
    这款包采用硬壳设计，防摔防压，出门再也不怕磕碰。
    内部分区超合理，主机、手柄、卡带、充电器都有专属位置。
    还有隐藏式支架设计，随时随地开玩，不用再找东西垫着。
    """
    
    try:
        segments = split_script(long_text.strip(), "chinese")
        print(json.dumps(segments, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"错误: {e}")
