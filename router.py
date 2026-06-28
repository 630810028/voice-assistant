"""xiangxiang router module"""
import asyncio, json, re
from typing import List, Dict, Any, Optional, Callable

from config import (
    AppContext, MODEL_NAME, DEBUG_SEARCH, DEBUG_WEATHER,
)
from config import get_system_prompt, clean_markdown
from tools import (
    _fetch_weather, _qweather_location, _qweather_req,
    get_current_time, safe_calculate,
    get_stock_price, translate_text, get_exchange_rate, track_package,
)
from checks import (
    _stream_response, _extract_numbers_from_text,
    validate_numeric_facts, _FACTUALITY_MAP,
    _MODE_TEMPERATURE, _MODE_PROMPTS,
)

# ══════════════════════════════════════════════════════════════
# 意图路由器：关键词匹配 → 预取工具 → 省掉 LLM 工具决策+自检
# ══════════════════════════════════════════════════════════════

# 城市名提取（正则）
_CITY_PATTERN = re.compile(
    r'([一-鿿]{2,5}?(?:市|区|县|省|州|镇|乡))'
    r'|'
    r'([一-鿿]{2,4}(?:东西湖|海淀|朝阳|浦东|南山|福田|宝安|龙岗|龙华|黄埔|天河|越秀|'
    r'白云|番禺|花都|增城|从化|南沙|禅城|南海|顺德|高明|三水|香洲|金湾|斗门|江城|阳东|阳西|'
    r'浈江|武江|曲江|乐昌|南雄|罗湖|盐田|坪山|光明|大鹏|美兰|琼山|秀英|龙华))'
)
_CITY_SIMPLE = re.compile(r'(北京|上海|广州|深圳|武汉|成都|杭州|南京|天津|重庆|苏州|西安|长沙|郑州|东莞|青岛|沈阳|宁波|昆明|大连|厦门|合肥|佛山|福州|哈尔滨|济南|温州|长春|石家庄|常州|泉州|南宁|贵阳|南昌|太原|烟台|嘉兴|南通|金华|珠海|惠州|徐州|海口|乌鲁木齐|兰州|呼和浩特|银川|西宁|拉萨|三亚|桂林|洛阳|扬州|镇江|泰州|盐城|绍兴|台州|丽水|衢州|舟山|湖州|威海|淄博|济宁|临沂|潍坊|泰安|日照|德州|聊城|滨州|菏泽|枣庄|东营|襄阳|宜昌|荆州|黄石|十堰|鄂州|荆门|孝感|黄冈|咸宁|随州|恩施|仙桃|潜江|天门|岳阳|株洲|湘潭|衡阳|邵阳|常德|郴州|永州|怀化|娄底|益阳|张家界)')

# 天数提取
_DAYS_PATTERN = re.compile(r'(\d+)天|(\d+)日|未来.?(\d+)|一[周个]|最近.?(\d+)|今[天明]|明[后天]|后[天日]|昨[天日]|最近')

def _extract_city(user_input: str) -> str:
    """从用户输入提取城市名。先最长匹配区/县，再回退城市列表。"""
    # 优先：区/县格式（3-6个中文字+区/县）→ 最精确
    m = re.search(r'([一-鿿]{3,6}(?:区|县))', user_input)
    if m:
        return m.group(0)
    # 其次：市格式
    m = re.search(r'([一-鿿]{2,5}市)', user_input)
    if m:
        return m.group(0)
    # 最后：已知城市列表
    m = _CITY_SIMPLE.search(user_input)
    if m:
        return m.group(0)
    return ""

def _extract_days(user_input: str) -> int:
    """从用户输入提取预报天数，默认3。"""
    m = _DAYS_PATTERN.search(user_input)
    if m:
        for g in m.groups():
            if g and g.isdigit():
                d = int(g)
                return min(d, 30)
        matched = m.group(0)
        if matched in ("今天", "今日", "今", "明", "明天", "明日"):
            return 2
        if matched in ("一周", "一个星期", "未来一周"):
            return 7
    return 3

def _extract_expression(user_input: str) -> str:
    """从用户输入提取数学表达式。"""
    m = re.search(r'(?:计算|算一下|等于|帮我算|算算)\s*[:：]?\s*(.+?)(?:$|[?？。！])', user_input)
    if m:
        return m.group(1).strip()
    m = re.search(r'([\d\s\+\-\*\/\(\)\.\^\s]{6,})', user_input)
    if m:
        return m.group(1).strip()
    return ""

# 压缩天气输出（省 60% token）
def _compact_weather(city: str, result: str) -> str:
    """将装饰性天气格式压缩为结构化紧凑格式。"""
    # 去掉 emoji、装饰符、冗余空格
    compact = re.sub(r'[🌡💧🌬👁📅⏰📍☁]', '', result)
    compact = re.sub(r'当前\s*', 'now:', compact)
    compact = re.sub(r'体感\s*', 'feel:', compact)
    compact = re.sub(r'\s*湿\s*度\s*', ' hum:', compact)
    compact = re.sub(r'\s*\|\s*', ' ', compact)
    compact = re.sub(r'\s*风\s*', ' wind:', compact)
    compact = re.sub(r'\s*能见度\s*', ' vis:', compact)
    compact = re.sub(r'降水\s*', ' pop:', compact)
    compact = re.sub(r'°C', 'C', compact)
    compact = re.sub(r'逐小时预报[：:]', 'hourly:', compact)
    compact = re.sub(r'\s+', ' ', compact)
    lines = [l.strip() for l in compact.split('\n') if l.strip()]
    # 每行一天，方便 LLM 逐天解析
    return f"QWeather|{city}\n" + "\n".join(lines)

# IntentRouter 路由表
# (patterns) → (tool_name, pre_fetch_fn, extract_args_fn, compact_fn)
def _compact_news(raw: str) -> str:
    """压缩新闻输出，每行一条，方便 LLM 逐条解析。"""
    compact = re.sub(r'[🔥📰●]', '', raw)
    compact = re.sub(r'\n\s*\n+', '\n', compact)
    compact = re.sub(r'[ \t]+', ' ', compact)
    lines = [l.strip() for l in compact.split('\n') if l.strip()]
    # 每行一条，前缀标记便于 LLM 识别条目
    numbered = [f"  {i+1}. {l}" for i, l in enumerate(lines)]
    return f"HotNews ({len(numbered)}条)\n" + "\n".join(numbered)


def _extract_news_query(user_input: str) -> str:
    """从用户输入提取搜索词：只去引导词，保留完整语义。"""
    # 只去明确的填充词，不动内容词（全量匹配，多次替换）
    _filler = r'(说说|讲讲|聊聊|看看|帮我|给我|搜一下|搜索|继续说|继续|再|再给我|一下|今天的|最近|有什么|有哪些)'
    q = re.sub(_filler, '', user_input).strip()
    # 压缩空白
    q = re.sub(r'\s+', ' ', q).strip()
    return q if q and len(q) >= 2 else "今日热点新闻"


# ── 新增提取函数 ──

def _extract_stock_symbol(user_input: str) -> str:
    """从用户输入提取股票代码或中文名。"""
    # 标准代码
    m = re.search(r'(SH\d{6}|SZ\d{6}|BJ\d{6}|HK\d{4,5}|\b[A-Z]{1,5}\b)', user_input, re.IGNORECASE)
    if m:
        return m.group(0)
    # 中文名
    names = ["茅台", "平安", "宁德", "比亚迪", "腾讯", "阿里", "美团", "百度",
             "京东", "快手", "小米", "苹果", "微软", "英伟达", "谷歌", "特斯拉"]
    for n in names:
        if n in user_input:
            return n
    return ""

def _extract_translate_text(user_input: str) -> Tuple[str, str]:
    """提取翻译文本和目标语言。"""
    # 去引导词
    q = re.sub(r'(翻译|译一下|帮我翻译|用(.{1,3})[语话]说|怎么翻译)', '', user_input).strip()
    # 提取目标语言
    target = "中文"
    lang_m = re.search(r'[译用](.{1,3})[语话]', user_input)
    if lang_m:
        t = lang_m.group(1)
        L = {"英": "英文", "日": "日语", "韩": "韩语", "法": "法语", "德": "德语",
             "俄": "俄语", "西": "西班牙语", "中": "中文"}
        target = L.get(t, t)
    elif re.search(r'英文|英语|English', user_input):
        target = "英文"
    elif re.search(r'日文|日语|Japanese', user_input):
        target = "日语"
    elif re.search(r'韩文|韩语|Korean', user_input):
        target = "韩语"
    return (q[:2000], target)

def _extract_currency(user_input: str) -> Tuple[str, str, float]:
    """提取货币换算参数。返回 (from, to, amount)。"""
    amount = 1.0
    amt_m = re.search(r'(\d+\.?\d*)\s*(元|块|美元|美金|欧元|日元|英镑|港币)?', user_input)
    if amt_m:
        amount = float(amt_m.group(1))
    from_cur = "USD"
    to_cur = "CNY"
    if re.search(r'美元|美金|USD|刀', user_input):
        from_cur = "USD"
    elif re.search(r'欧元|EUR', user_input):
        from_cur = "EUR"
    elif re.search(r'日元|JPY', user_input):
        from_cur = "JPY"
    elif re.search(r'英镑|GBP', user_input):
        from_cur = "GBP"
    elif re.search(r'港币|HKD|港元', user_input):
        from_cur = "HKD"
    elif re.search(r'人民币|CNY|元|块', user_input):
        from_cur = "CNY"
    if re.search(r'人民币|CNY|换.*元|换.*块|换人民币', user_input):
        to_cur = "CNY"
    elif re.search(r'美元|美金|USD', user_input) and from_cur != "USD":
        to_cur = "USD"
    elif re.search(r'欧元|EUR', user_input) and from_cur != "EUR":
        to_cur = "EUR"
    return (from_cur, to_cur, amount)

def _extract_tracking_number(user_input: str) -> str:
    """提取快递单号。"""
    m = re.search(r'\b([A-Za-z]{2}\d{8,20}|\d{10,20})\b', user_input)
    if m:
        return m.group(0)
    # 去掉引导词
    q = re.sub(r'(快递|物流|包裹|单号|查询|查一下|帮我查|看看)', '', user_input).strip()
    m2 = re.search(r'([A-Za-z0-9]{8,30})', q)
    return m2.group(0) if m2 else ""

_INTENT_TABLE = [
    (("天气", "气温", "下雨", "刮风", "湿度", "温度", "几度", "预报", "weather",
      "晴天", "阴天", "多云", "下雪", "台风", "暴雨", "雷阵雨", "雾霾",
      "多少度", "什么天", "气象", "降水"),
     "get_weather", _fetch_weather, _extract_city, _compact_weather),
    (("计算", "算一下", "等于", "多少加", "多少减", "多少乘", "多少除",
      "帮我算", "算算", "公式", "×", "÷", "平方", "开方", "根号"),
     "calculate", safe_calculate, _extract_expression, None),
    (("几点", "几号", "星期几", "今天日期", "现在时间", "当前时间", "今天星期"),
     "get_current_time", get_current_time, None, None),
    # ── P0/P1/P2 快速通道 ──
    (("股价", "股票", "行情", "涨跌", "涨停", "跌停", "K线", "市值", "市盈率",
      "茅台", "宁德", "比亚迪", "腾讯控股", "港股"),
     "get_stock_price", get_stock_price, _extract_stock_symbol, None),
    (("翻译", "译", "怎么说", "什么意思", "怎么翻译",
      "英语", "英文", "日语", "日文", "韩语", "韩文", "法语", "德语"),
     "translate", translate_text, _extract_translate_text, None),
    (("汇率", "换汇", "换算", "换多少", "等于多少", "折合", "兑换",
      "美元", "美金", "欧元", "日元", "英镑", "港币", "换人民币"),
     "get_exchange_rate", get_exchange_rate, _extract_currency, None),
    (("快递", "物流", "包裹", "单号", "到哪了", "派送", "签收"),
     "track_package", track_package, _extract_tracking_number, None),
]

def route_intent(user_input: str, city: str = "", days: int = 3) -> Optional[Dict[str, Any]]:
    """意图路由：命中 → 返回预取结果；未命中 → None。"""
    for patterns, tool_name, fetch_fn, extract_fn, compact_fn in _INTENT_TABLE:
        if not any(p in user_input for p in patterns):
            continue
        # 提取参数
        args = []
        if extract_fn is not None:
            extracted = extract_fn(user_input)
            if extracted:
                args.append(extracted)
            elif tool_name == "calculate":
                continue  # 未提取到表达式则跳过
        # 预取工具
        try:
            if tool_name == "get_weather":
                c = args[0] if args else city
                if not c:
                    return None
                # 校验城市 ID：必须为中国城市（ID 以 101 开头）
                loc_id = _qweather_location(c)
                if not loc_id or not str(loc_id).startswith("101"):
                    if DEBUG_WEATHER:
                        print(f"[DEBUG 天气] 城市 '{c}' 未匹配到有效的中国城市 ID（got: {loc_id}），交给 LLM")
                    return None
                d = _extract_days(user_input)
                raw = fetch_fn(c, d)
                compact = compact_fn(c, raw) if compact_fn and raw and not raw.startswith("⚠️") else raw
                return {
                    "tool": tool_name,
                    "raw": raw,
                    "compact": compact,
                    "city": c,
                    "days": d,
                }
            elif tool_name == "calculate":
                expr = args[0] if args else ""
                raw = fetch_fn(expr)
                return {"tool": tool_name, "raw": raw}
            elif tool_name == "get_current_time":
                raw = fetch_fn()
                return {"tool": tool_name, "raw": raw}
            elif tool_name == "get_daily_news":
                raw = fetch_fn()
                compact = compact_fn(raw) if compact_fn and raw else raw
                return {"tool": tool_name, "raw": raw, "compact": compact}
            elif tool_name == "search_news":
                query = args[0] if args else "今日热点"
                raw = fetch_fn(query)
                compact = compact_fn(raw) if compact_fn and raw else raw
                return {"tool": tool_name, "raw": raw, "compact": compact, "query": query}
            elif tool_name in ("get_stock_price", "translate", "get_exchange_rate",
                               "track_package"):
                # 通用快速通道：提取参数 → 调用 → 返回
                if tool_name == "get_stock_price":
                    symbol = args[0] if args else ""
                    if not symbol:
                        return None
                    raw = fetch_fn(symbol)
                elif tool_name == "translate":
                    if len(args) >= 2:
                        raw = fetch_fn(args[0], args[1])
                    else:
                        return None
                elif tool_name == "get_exchange_rate":
                    if len(args) >= 3:
                        raw = fetch_fn(args[0], args[1], args[2])
                    else:
                        return None
                elif tool_name == "track_package":
                    tn = args[0] if args else ""
                    if not tn:
                        return None
                    raw = fetch_fn(tn)
                else:
                    raw = fetch_fn(*args) if args else fetch_fn()
                return {"tool": tool_name, "raw": raw, "compact": raw}
        except Exception:
            return None
    return None


async def _fast_answer(
    ctx: "AppContext",
    messages: List[Dict[str, Any]],
    pre_fetch: Dict[str, Any],
    current_date: str = "",
    on_sentence: Optional[Callable[[str], Awaitable[None]]] = None,
) -> Optional[str]:
    """单次 LLM 调用生成回答：预取数据已嵌入 system prompt，不需要工具选择。"""
    tool_name = pre_fetch["tool"]
    compact = pre_fetch.get("compact", pre_fetch.get("raw", ""))
    city = pre_fetch.get("city", "")
    days_val = pre_fetch.get("days", 3)

    # 构建事实注入
    day_count = 0
    date_range = ""
    if tool_name == "get_weather":
        dates = re.findall(r'\d{4}-\d{2}-\d{2}', str(compact))
        day_count = len(dates)
        if dates:
            date_range = f"，覆盖 {dates[0]} 至 {dates[-1]}"
    if tool_name == "get_weather":
        fact_block = (
            f"\n【预取数据 - {tool_name}（共 {day_count} 天{date_range}）】\n"
            f"以下是从和风天气 API 获取的完整 {day_count} 天预报数据，每天一行：\n"
            f"{compact}\n"
            f"【强制指令】数据包含完整的 {day_count} 天预报。"
            f"用户要几天就逐天列出几天。严禁说「只有3天」「数据不足」。"
            f"先复述日期范围和关键气温，再逐日简要列出。\n"
        )
    elif tool_name == "calculate":
        fact_block = (
            f"\n【预取数据 - {tool_name}】\n{compact}\n"
            f"【强制指令】以上是精确计算结果。直接引用该结果，不修改、不近似、不加额外解释。\n"
        )
    elif tool_name == "get_current_time":
        fact_block = (
            f"\n【预取数据 - {tool_name}】\n{compact}\n"
            f"【强制指令】以上是系统实时时间。直接引用，不修改格式、不猜测其他时区。\n"
        )
    elif tool_name in ("get_daily_news", "search_news"):
        _all_items = re.findall(r'^\s*\d+\.', str(compact), re.MULTILINE)
        item_count = len(_all_items)
        fact_block = (
            f"\n【预取数据 - {tool_name}（{item_count}条）】\n{compact}\n"
            f"百度热搜就是今天正在发生的新闻。直接列举Top10，别说找不到。\n"
        )
    elif tool_name in ("get_stock_price", "translate", "get_exchange_rate",
                       "track_package"):
        fact_block = (
            f"\n【预取数据 - {tool_name}】\n{compact}\n"
            f"【强制指令】以上是精确实时数据。直接引用，不修改不近似。\n"
        )
        if tool_name == "translate":
            fact_block = (
                f"\n【预取数据 - {tool_name}】\n{compact}\n"
                f"【强制指令】以上是翻译结果。复述翻译内容即可，不用解释。\n"
            )
    else:
        fact_block = (
            f"\n【预取数据 - {tool_name}】\n{compact}\n"
            f"【指令】以上是唯一的实时数据来源。先复述关键数据，再回答。\n"
        )

    # 注入白名单（省掉单独的注入轮）
    whitelist_prompt = ""
    if tool_name in ("get_weather", "calculate", "get_current_time",
                     "get_stock_price", "get_exchange_rate"):
        nums = _extract_numbers_from_text(str(compact))
        if nums:
            whitelist_prompt = f"\n合法数值: {', '.join(sorted(nums)[:30])}\n"

    # 重建 system prompt：嵌入数据
    sys_msg = messages[0]["content"] if messages else ""
    sys_msg += fact_block + whitelist_prompt
    messages[0] = {"role": "system", "content": sys_msg}
    if DEBUG_WEATHER:
        # 确认数据已注入
        date_count = len(re.findall(r'\d{4}-\d{2}-\d{2}', sys_msg))
        print(f"[DEBUG 快速通道] system prompt 共 {len(sys_msg)} 字符，包含 {date_count} 个日期")

    # 标记用户问题已处理，根据工具类型设置模式
    tool_mode = _FACTUALITY_MAP.get(tool_name, "advisory")
    ctx.current_mode = tool_mode
    ctx.tool_results = {tool_name: str(compact)}
    temp = _MODE_TEMPERATURE.get(tool_mode, 0.3)
    print(f"\n⚡ 快速通道（{tool_name}，{tool_mode}模式）：数据已预取，一次生成")

    # advisory 工具不走快速通道：数据质量不可控，必须让 LLM 自主调工具
    if tool_mode != "strict":
        return None
    # strict 工具：确定性数据，一次调用即可
    try:
        content, _, p, c = await _stream_response(
            messages, on_sentence=on_sentence, tool_choice="none",
            temperature=temp,
        )
        print(f"📊 API 调用 — 输入: {p}, 输出: {c}")
        print(f"📊 [累计Token] 输入: {p}, 输出: {c}, 合计: {p + c}")

        if content:
            return content
    except Exception as e:
        print(f"⚠️ 快速通道失败：{type(e).__name__}，降级到标准流程")
        return None

    return None



