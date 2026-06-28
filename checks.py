"""xiangxiang checks module"""
import asyncio, json, re, time
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable, Awaitable

from config import (
    AppContext, async_client, MODEL_NAME, DEBUG_SEARCH, DEBUG_WEATHER,
    tools,
)
from config import record_user_feedback

# ========== 防幻觉：工具事实性分级 ==========
# strict: 数据必须来自工具返回，数字/事实不可编造
# advisory: 数据来自搜索，须标注来源
# none: 无事实约束
_FACTUALITY_MAP: Dict[str, str] = {
    "get_weather":       "strict",
    "calculate":         "strict",
    "get_current_time":  "strict",
    "get_stock_price":   "strict",
    "translate":         "strict",
    "get_exchange_rate": "strict",
    "track_package":     "strict",
    "web_search":        "advisory",
    "search_news":       "advisory",
    "get_daily_news":    "advisory",
    "get_webpage_content": "advisory",
    "ask_clarification": "none",
}

_MODE_PROMPTS = {
    "strict": (
        "\n🔍【严格事实模式】你正处于严格事实模式。\n"
        "【先复述再回答】先原样复述工具返回中的关键数据，再基于复述的数据生成回答。\n"
        "   示例——用户：明天天气？工具返回：6/8 小雨 17~21°C\n"
        "   ✅ 正确：和风天气返回：6月8日小雨，17°C~21°C。所以明天是小雨天气，气温17到21度。\n"
        "   ❌ 错误：明天多云转晴，22°C~30°C。（编造了不存在的数字，而且没复述）\n"
        "   示例——用户：未来一周天气？工具返回：3天数据 6/7-6/9\n"
        "   ✅ 正确：和风天气返回了6月7日至9日共3天的数据：7日小雨17~25°C，8日小雨17~21°C，9日阵雨17~27°C。\n"
        "          目前只有这3天的确切数据，6月10日及之后的天气暂未获取到。\n"
        "   ❌ 错误：（编造6/10-6/13的数据）——即使只编造1天也是严重违规。\n"
        "1.【自检断言】你输出的每一个日期、数字、温度、百分比，必须能在下方工具返回中找到完全一致的原文。\n"
        "2.【来源锚定】所有事实数据必须标注来源工具（例如「和风天气数据显示」「计算结果显示」）。\n"
        "3.【高阈值拒绝】数据不足时直接说「目前数据只覆盖到X天，之后的数据暂未获取」，\n"
        "   绝不补全、推测、美化。这是专业素养，不是失败。\n"
        "4.【禁止幻觉】如果你不确定某个数字，就说「该数据未在返回结果中找到」。\n"
        "   宁可多一个「不确定」，不编造一个数字。\n"
        "5.【边界不可逾越】工具返回末尾有「数据边界」标记，边界之外的数据绝对不存在，不得提及。\n"
    ),
    "advisory": (
        "\n📋【半事实模式】你处于搜索模式。\n"
        "1. 只使用搜索工具返回的具体信息，每条信息注明来源标题。\n"
        "2. 搜索结果未提及的内容，明确说「搜索结果中未找到相关信息」。\n"
        "3. 不确定的地方必须说明，不把猜测当事实。\n"
    ),
    "free": "",
}

_MODE_TEMPERATURE = {"strict": 0.0, "advisory": 0.3, "free": None}  # None=API默认

def _compute_mode(tool_names: List[str]) -> str:
    """根据调用的工具名计算当前模式：strict > advisory > free。"""
    levels = {"strict": 2, "advisory": 1, "none": 0}
    max_level = 0
    for name in tool_names:
        level = levels.get(_FACTUALITY_MAP.get(name, "none"), 0)
        if level > max_level:
            max_level = level
    if max_level >= 2:
        return "strict"
    elif max_level >= 1:
        return "advisory"
    return "free"

def _collect_tool_results(tool_messages: List[Dict[str, Any]]) -> str:
    """收集本轮工具返回的核心数据，拼接为自检参考文本。"""
    parts = []
    for tm in tool_messages:
        content = tm.get("content", "")
        if content and len(content) > 10:
            parts.append(content[:600])
    return "\n---\n".join(parts)


def _extract_number_whitelist(tool_results: Dict[str, str]) -> str:
    """从工具返回中提取所有数字（含中文数字），构建可用数值白名单提示。"""
    all_numbers = set()
    # 日期格式
    date_pattern = re.compile(r'(\d{4}-\d{2}-\d{2}|\d{1,2}月\d{1,2}日|\d{1,2}:\d{2}|星期[一二三四五六日])')
    # 阿拉伯数字 + 可选单位后缀
    num_pattern = re.compile(r'(?<!\d)(-?\d+(?:\.\d+)?)(?:°C|℃|度|级|km|%|天|°|成|毫米|厘米|米)?(?!\d)')
    # 中文数字（常见天气/时间表达）
    cn_num_map = {
        "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
        "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
        "零级": "0级", "一级": "1级", "二级": "2级", "三级": "3级", "四级": "4级",
        "五级": "5级", "六级": "6级", "七级": "7级", "八级": "8级",
    }
    cn_num_context = re.compile(
        r'([一二两三四五六七八九十])(?:十([一二三四五六七八九]))?'
        r'(?:°C|℃|度|级|天|成|个百分点|毫米|厘米|米|km|%)?'
    )
    # 百分比独立匹配
    pct_pattern = re.compile(r'(?:降水|降雨|降雪|概率|pop)[：:\s]*(\d{1,3})\s*%?', re.IGNORECASE)

    for content in tool_results.values():
        if not content:
            continue
        # 日期
        for m in date_pattern.finditer(content):
            all_numbers.add(m.group(0))
        # 阿拉伯数字
        for m in num_pattern.finditer(content):
            val = m.group(1)
            if val and (abs(float(val)) > 0.01 or val == "0"):
                all_numbers.add(val)
        # 百分比
        for m in pct_pattern.finditer(content):
            all_numbers.add(f"{m.group(1)}%")
        # 中文数字
        for m in cn_num_context.finditer(content):
            matched = m.group(0)
            if matched and len(matched) >= 1:
                all_numbers.add(matched)

    if not all_numbers:
        return ""

    nums_list = sorted(all_numbers, key=lambda x: str(x))[:50]
    return (
        "\n📊【可用数据白名单】以下是从工具返回中提取的唯一合法数值。"
        "你只能使用这个集合内的数值（含等价表达如18≈十八），不得使用任何集合外的数字：\n"
        f"  {', '.join(nums_list)}\n"
        "违规示例：如果白名单最高温度是 27，你说 30 就是严重幻觉。\n"
    )

# ========== 天气工具（和风天气优先，wttr.in 备用）==========
# ── 感知层 v2：LLM 语义分析 + 关键词降级 ──

# 缓存感知提示模板（只构造一次）
_PERCEIVE_PROMPT_PREFIX = (
    "分析用户输入，只返回JSON（不要Markdown，不要解释）：\n"
    '{"intent":"chat|news|fact_check|command",'
    '"sentiment":"positive|negative|urgent|curious|neutral",'
    '"is_followup":true|false,'
    '"needs_search":true|false,'
    '"needs_clarification":true|false,'
    '"topic_keywords":["关键词1","关键词2"]}\n\n'
    "【对话历史】\n"
)

_PERCEIVE_VALID_INTENTS = {"chat", "news", "fact_check", "command"}
_PERCEIVE_VALID_SENTIMENTS = {"positive", "negative", "urgent", "curious", "neutral"}


async def _perceive_llm(user_input: str, history: List[Dict], current_date: str) -> dict:
    """LLM 语义感知：一次轻量调用（~200 tokens），返回结构化感知结果。"""
    # 压缩历史：最近 2 轮，每轮截断到 60 字
    history_lines = []
    for m in history[-4:]:
        role_tag = "用户" if m["role"] == "user" else "象象"
        content = m.get("content", "")[:60]
        history_lines.append(f"{role_tag}: {content}")
    history_str = "\n".join(history_lines) if history_lines else "（新对话）"

    prompt = _PERCEIVE_PROMPT_PREFIX + f"{history_str}\n\n【用户输入】{user_input}\nJSON:"

    response = await async_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        temperature=0.0,
        stream=False,
    )
    raw = response.choices[0].message.content.strip()
    # 清洗可能的 markdown 代码块
    raw = re.sub(r'^```\w*\n?', '', raw)
    raw = re.sub(r'\n?```$', '', raw)

    parsed = json.loads(raw)
    intent = parsed.get("intent", "chat")
    sentiment = parsed.get("sentiment", "neutral")
    keywords = parsed.get("topic_keywords", [])

    return {
        "intent": intent if intent in _PERCEIVE_VALID_INTENTS else "chat",
        "sentiment": sentiment if sentiment in _PERCEIVE_VALID_SENTIMENTS else "neutral",
        "is_followup": bool(parsed.get("is_followup", False)),
        "needs_search": bool(parsed.get("needs_search", False)),
        "needs_clarification": bool(parsed.get("needs_clarification", False)),
        "topic_keywords": keywords if isinstance(keywords, list) else [],
    }


def _perceive_keywords(user_input: str, history: list[dict], current_date: str) -> dict:
    """关键词感知（降级路径）：快速但粗糙的意图/情感分类。"""
    result = {
        "intent": "chat",
        "sentiment": "neutral",
        "is_followup": False,
        "needs_search": False,
        "needs_clarification": False,
        "topic_keywords": [],
    }

    # ── 1. 意图分类 ──
    news_kw = ["最新", "今天", "新闻", "刚刚", "实时", "最近", "发生", "目前",
               "今日", "本周", "本月", "刚刚发布", "快讯", "头条",
               "随便说说", "随便聊聊", "聊聊", "说来听听", "唠唠"]
    fact_kw = ["什么是", "怎么", "为什么", "多少", "哪里", "哪个", "谁", "何时",
               "如何", "怎样", "下载", "安装", "教程", "怎么用", "怎么弄",
               "定义", "解释", "原理", "区别", "对比"]
    command_kw = ["设置", "切换", "换", "关闭", "打开", "用", "语音", "静音"]
    broad_kw = ["今天有什么", "最近有什么", "有什么大事", "有什么新闻", "怎么样"]

    if any(kw in user_input for kw in news_kw):
        result["intent"] = "news"
        result["needs_search"] = True
    elif any(kw in user_input for kw in command_kw) and len(user_input) < 15:
        result["intent"] = "command"
    elif any(kw in user_input for kw in fact_kw):
        result["intent"] = "fact_check"
        result["needs_search"] = True  # 事实类/操作类查询必须搜索，不能凭训练数据猜

    if any(kw in user_input for kw in broad_kw) or \
       (result["intent"] == "news" and len(user_input) < 8):
        result["needs_clarification"] = True

    # ── 2. 情感分析 ──
    if any(kw in user_input for kw in ["快", "急", "马上", "赶紧", "立刻", "紧急", "速度"]):
        result["sentiment"] = "urgent"
    elif any(kw in user_input for kw in ["烦", "气", "糟糕", "讨厌", "难过", "失望", "生气", "唉", "无语", "郁闷"]):
        result["sentiment"] = "negative"
    elif any(kw in user_input for kw in ["谢谢", "好", "棒", "喜欢", "哈哈", "开心", "不错", "厉害", "太棒了", "赞"]):
        result["sentiment"] = "positive"
    elif any(kw in user_input for kw in ["好奇", "想知道", "了解", "探索", "发现"]):
        result["sentiment"] = "curious"

    # ── 3. 追问检测 ──
    if history:
        followup_kw = ["呢", "还有吗", "继续", "然后呢", "再", "其他", "另外",
                       "详细", "具体", "多说", "展开", "接着"]
        if any(kw in user_input for kw in followup_kw) or len(user_input) <= 5:
            result["is_followup"] = True

    # ── 4. 提取主题关键词 ──
    stop_words = {"的", "了", "是", "我", "你", "他", "她", "它", "们", "在", "有",
                  "和", "与", "或", "吗", "呢", "啊", "吧", "呀", "哦", "嗯", "这", "那"}
    chars = re.findall(r'[一-鿿]{2,}', user_input)
    result["topic_keywords"] = [c for c in chars if c not in stop_words][:5]

    return result


async def perceive(user_input: str, history: list[dict], current_date: str) -> dict:
    """感知层：关键词优先（零延迟），低置信度时 LLM 增强。"""
    result = _perceive_keywords(user_input, history, current_date)

    # 判断是否需要 LLM 增强：较长输入但无主题词 / 意图模糊
    needs_llm = (
        not result["topic_keywords"]
        and len(user_input) > 50
        and result["intent"] == "chat"
    )
    if not needs_llm:
        return result

    try:
        llm_result = await _perceive_llm(user_input, history, current_date)
        # 合并：LLM 结果优先，但保留关键词兜底
        if llm_result.get("topic_keywords"):
            result["topic_keywords"] = llm_result["topic_keywords"]
        if llm_result.get("intent", "chat") != "chat":
            result["intent"] = llm_result["intent"]
            result["needs_search"] = llm_result.get("needs_search", False)
            result["needs_clarification"] = llm_result.get("needs_clarification", False)
        result["sentiment"] = llm_result.get("sentiment", result["sentiment"])
        result["is_followup"] = llm_result.get("is_followup", result["is_followup"])
    except Exception:
        if DEBUG_SEARCH:
            import traceback
            print(f"[DEBUG 感知] LLM 增强失败，使用关键词结果：{traceback.format_exc()}")

    return result


async def self_check_answer(
    question: str,
    answer: str,
    search_results: list[str],
    current_date: str,
) -> str:
    """回答自检：检查准确性、完整性、时效性，有问题直接修正。

    只在有搜索结果时运行自检；纯闲聊跳过。
    自检失败不影响主流程，返回原始回答兜底。
    """
    # 太短的回答不自检（如"好的""嗯嗯""再见"等社交用语）
    if not search_results or len(answer) < 30:
        return answer

    # 收集最近 3 条搜索结果（过多会稀释重点）
    recent = search_results[-3:]
    # 每条搜索结果截断到 300 字，控制 prompt 长度
    truncated = []
    for r in recent:
        if len(r) > 300:
            truncated.append(r[:300] + "...")
        else:
            truncated.append(r)

    check_prompt = (
        f"你是象象的质检员。审查以下回答，直接输出修正版（合格则原样输出），不要解释。\n"
        f"【当前日期】{current_date}\n"
        f"【用户问题】{question}\n"
        f"【搜索结果（唯一事实依据）】\n{chr(10).join(truncated) if truncated else '（无搜索结果——回答中不得出现任何具体数据/日期/事件）'}\n"
        f"【待审查回答】\n{answer}\n\n"
        "审查规则（逐条检查）：\n"
        "1. 凡带具体数字/日期/百分比/人名/事件名的内容，必须能在搜索结果中找到原文支撑。找不到的一律删除或改为'暂无确切数据'。\n"
        "2. 回答中的时间表述（今天/昨日/本周/刚刚/近日）必须与当前日期吻合，不得滞后。\n"
        "3. 不得添加搜索结果中没有的细节、背景、原因分析。推测必须标注'可能是'或'据推测'。\n"
        "4. 搜索结果为空时，回答中绝对禁止出现任何具体事实陈述。只能回复'暂未找到相关信息'。\n\n"
        "直接输出修正版回答（只输出回答正文）："
    )

    try:
        response = await async_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": check_prompt}],
            stream=False,
            max_tokens=3000,
        )
        checked = response.choices[0].message.content
        if checked and len(checked.strip()) >= 10:
            if DEBUG_SEARCH:
                print(f"\n[DEBUG 自检] 已通过质检")
            return checked.strip()
        return answer
    except Exception as e:
        if DEBUG_SEARCH:
            print(f"[DEBUG 自检] 质检失败（跳过）: {type(e).__name__}")
        return answer


async def self_check_answer_strict(
    question: str,
    answer: str,
    tool_results: Dict[str, str],
    current_date: str,
) -> str:
    """严格事实模式自检：强制检查回答中数字/事实是否来自工具返回。
    与 self_check_answer 不同：不依赖 search_results，覆盖天气/计算/时间等所有 strict 工具。
    自检失败不影响主流程，返回原始回答兜底。
    """
    if not tool_results or len(answer) < 20:
        return answer

    # 拼接工具返回
    combined = "\n---\n".join(
        v[:500] for v in tool_results.values() if v and len(v) > 10
    )
    if not combined:
        return answer

    check_prompt = (
        f"你是象象的严格事实质检员。审查以下回答是否包含工具返回中不存在的事实。\n"
        f"【当前日期】{current_date}\n"
        f"【用户问题】{question}\n"
        f"【工具返回（唯一事实来源）】\n{combined}\n"
        f"【待审查回答】\n{answer}\n\n"
        "审查规则（严格执行）：\n"
        "1. 回答中每一个数字（温度、日期、百分比、数量）必须在工具返回中找到完全一致的值。\n"
        "   找不到的 → 删除该数字，改为「数据未覆盖到该时段」或直接删除整句。\n"
        "2. 回答中每一句事实陈述（如「明天会下雨」）必须在工具返回中找到对应描述。\n"
        "   找不到的 → 改为「根据已获取的数据，未找到关于X的信息」。\n"
        "3. 工具返回只覆盖了部分时段（如3天预报），回答却暗示覆盖了更多时段 →\n"
        "   必须明确标注「工具仅返回了X天数据」，超出部分直接删除。\n"
        "4. 回答中「可能」「大概」「预计」等模糊词如果背后没有工具数据支撑 → 删除。\n\n"
        "输出修正后的回答（仅输出回答本身，不要加任何前缀后缀）。\n"
        "如果原回答完全合格，原样输出。"
    )

    try:
        response = await async_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": check_prompt}],
            stream=False,
            max_tokens=3000,
        )
        checked = response.choices[0].message.content
        if checked and len(checked.strip()) >= 10:
            if DEBUG_SEARCH:
                print(f"\n[DEBUG 严格自检] 已通过质检")
            return checked.strip()
        return answer
    except Exception as e:
        if DEBUG_SEARCH:
            print(f"[DEBUG 严格自检] 质检失败（跳过）: {type(e).__name__}")
        return answer


SentenceCallback = Callable[[str], Awaitable[None]]


async def _retry_api(fn, max_retries: int = 3, base_delay: float = 1.0):
    """指数退避重试 API 调用。网络错误自动重试，4xx 错误不重试。"""
    last_err = None
    for attempt in range(max_retries):
        try:
            return await fn()
        except Exception as e:
            last_err = e
            # HTTP 4xx 不重试（客户端错误）
            err_str = str(e).lower()
            if '401' in err_str or '403' in err_str or '404' in err_str or '400' in err_str:
                raise
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            if DEBUG_SEARCH:
                print(f"[DEBUG] API 调用失败 (尝试 {attempt+1}/{max_retries})，{delay:.1f}s 后重试: {type(e).__name__}")
            await asyncio.sleep(delay)
    raise last_err  # type: ignore[misc]


async def _stream_response(
    messages: List[Dict[str, Any]],
    on_sentence: Optional[SentenceCallback] = None,
    tool_choice: Optional[str] = None,
    temperature: Optional[float] = None,
) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]], int, int]:
    """异步流式调用 API，逐句回调 on_sentence。
    temperature: None=API默认, 0=严格事实, 0.3=半事实
    返回 (content, tool_calls, prompt_tokens, completion_tokens)。"""
    kwargs: Dict[str, Any] = dict(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    if tool_choice == "none":
        kwargs["tool_choice"] = "none"
    else:
        kwargs["tools"] = tools

    stream = await _retry_api(lambda: async_client.chat.completions.create(**kwargs))
    full_text = ""
    sentence_buf = ""
    tool_calls_data: Dict[int, Dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0

    async for chunk in stream:
        # 捕获 Token 用量（DeepSeek / OpenAI 在 final chunk 中返回）
        if chunk.usage:
            prompt_tokens = chunk.usage.prompt_tokens or 0
            completion_tokens = chunk.usage.completion_tokens or 0

        delta = chunk.choices[0].delta if chunk.choices else None
        if not delta:
            continue

        # 内容流式输出，保留原始换行格式，按句子+换行分割
        if delta.content:
            sentence_buf += delta.content
            full_text += delta.content
            while on_sentence:
                # 优先按句子边界（。！？）分割
                m = re.search(r'[。！？.!?]', sentence_buf)
                if m:
                    idx = m.end()
                    sentence = sentence_buf[:idx]
                    sentence_buf = sentence_buf[idx:]
                    await on_sentence(sentence)
                    continue
                # 再按换行分割（保留 \n，终端会自然换行）
                m = re.search(r'\n', sentence_buf)
                if m:
                    idx = m.end()
                    sentence = sentence_buf[:idx]
                    sentence_buf = sentence_buf[idx:]
                    await on_sentence(sentence)
                    continue
                break

        # 工具调用流式累积（OpenAI 兼容）
        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_calls_data:
                    tool_calls_data[idx] = {"id": "", "function": {"name": "", "arguments": ""}}
                if tc.id:
                    tool_calls_data[idx]["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        tool_calls_data[idx]["function"]["name"] += tc.function.name
                    if tc.function.arguments:
                        tool_calls_data[idx]["function"]["arguments"] += tc.function.arguments

    # 冲刷剩余缓冲区（保留原有格式，不 strip）
    if sentence_buf and on_sentence:
        await on_sentence(sentence_buf)

    if tool_calls_data:
        tcs = []
        for idx in sorted(tool_calls_data.keys()):
            tc = tool_calls_data[idx]
            tcs.append({"id": tc["id"], "type": "function", "function": tc["function"]})
        return (full_text or None, tcs, prompt_tokens, completion_tokens)

    return (full_text or None, None, prompt_tokens, completion_tokens)


# ========== 并行工具执行引擎 ==========
def _extract_numbers_from_text(text: str) -> set:
    """从文本中提取所有数值（阿拉伯数字）。"""
    nums = set()
    for m in re.finditer(r'(?<!\d)(-?\d+(?:\.\d+)?)\s*(?:°?C|℃|度|级|km|%|天|°)?', text):
        nums.add(m.group(1))
    return nums


def validate_numeric_facts(answer: str, tool_results: Dict[str, str],
                           current_mode: str = "strict") -> Optional[str]:
    """正则数值校验器：检查回答中的数字是否在工具返回的白名单内。
    返回 None=通过，返回 str=警告信息。零 token 开销。
    """
    # 构建白名单
    whitelist = set()
    for content in tool_results.values():
        if content:
            whitelist.update(_extract_numbers_from_text(content))
            content_clean = re.sub(r'【数据边界.*?】', '', content)
            whitelist.update(_extract_numbers_from_text(content_clean))

    if not whitelist:
        return None

    # 提取回答中的数字
    answer_nums = _extract_numbers_from_text(answer)
    # 排除常见的非数据数字（Markdown序号、年份等）
    exclude = set()
    for n in answer_nums:
        try:
            v = float(n)
            if v < -100 or (0 < v < 0.01 and v != 0):
                exclude.add(n)
        except ValueError:
            exclude.add(n)
    answer_nums -= exclude

    # 找不在白名单中的数字
    rogue = []
    for n in sorted(answer_nums, key=lambda x: float(x) if x.replace('.','').replace('-','').isdigit() else 0):
        if n in whitelist:
            continue
        # 模糊匹配：允许 ±1 的微小偏差（四舍五入等）
        try:
            v = float(n)
            matched = False
            for w in whitelist:
                try:
                    wv = float(w)
                    if abs(v - wv) <= 1.0 and v > 0:
                        matched = True
                        break
                except ValueError:
                    pass
            if matched:
                continue
        except ValueError:
            pass
        rogue.append(n)

    if rogue:
        contexts = []
        for n in rogue[:3]:
            # 用正则找数字出现位置（包含前后缀）
            m = re.search(rf'(?s)(.{{0,15}}){re.escape(n)}(.{{0,15}})', answer)
            if m:
                ctx_text = (m.group(1) + '【' + n + '】' + m.group(2)).replace('\n', ' ').strip()
                contexts.append(f"「{ctx_text}」")
            else:
                contexts.append(f"数值{n}")
        return f"⚠️ 检测到可能非工具来源的数值：{' | '.join(contexts)}"
    return None


def detect_user_feedback(user_input: str) -> Optional[str]:
    """检测用户输入中是否包含对上一轮回答的不满信号。"""
    for pattern, sig_type in _CORRECTION_PATTERNS:
        if pattern.search(user_input):
            return sig_type
    return None


