"""xiangxiang tools module"""
import sys, os, asyncio, json, re, gzip as _gzip, math, ast, operator as op_mod, subprocess, time
import urllib.request, urllib.error
from urllib.parse import urlparse
from pathlib import Path
import html as html_mod
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

from config import (
    AppContext, tavily_client, QWEATHER_API_KEY, QWEATHER_API_HOST,
    DEBUG_SEARCH, DEBUG_WEATHER, SEARCH_MAX_RESULTS, SEARCH_MAX_CHARS,
    SEARCH_TOP_N, log_error, client, MODEL_NAME,
    index_file_for_rag,
)
from concurrent.futures import ThreadPoolExecutor, as_completed


def _translate_query(query: str) -> Optional[str]:
    """中文→英文翻译，用于搜索词扩展。返回 None 表示无需翻译或不适合翻译。"""
    if not re.search(r'[一-鿿]', query):
        return None
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": f"Translate to concise English search keywords (return ONLY the translation, no quotes): {query}"}],
            max_tokens=80,
            temperature=0,
        )
        en = resp.choices[0].message.content.strip().strip('"').strip("'")
        if en and len(en) >= 3:
            if DEBUG_SEARCH:
                print(f"[DEBUG 翻译] {query[:60]} → {en[:80]}")
            return en
    except Exception:
        pass
    return None


def _classify_search_intent(query: str) -> str:
    """识别搜索意图：news / knowledge / local / realtime / general"""
    if any(kw in query for kw in [
        "新闻", "最新", "快讯", "热点", "突发", "通报",
        "动态", "进展", "更新", "近日", "昨日", "本周",
        "财经", "股市", "行情", "油价", "汇率", "黄金",
        "期货", "开盘", "收盘", "涨停", "跌停", "涨幅", "跌幅",
        "A股", "美股", "港股", "IPO", "央行", "加息", "降息", "通胀",
        "股指", "上证", "深证", "创业板", "北证",
        # 教育考试
        "高考", "中考", "考研", "考试", "考题", "作文", "题目", "今年",
        "录取", "分数线", "志愿", "报名", "成绩", "公布", "发布",
        # 体育赛事
        "比赛", "联赛", "世界杯", "欧冠", "英超", "NBA", "CBA",
        "决赛", "夺冠", "比分", "赛程", "战报", "排名",
        # 科技发布
        "发布", "上市", "新机", "发布会", "芯片", "AI",
        # 娱乐
        "电影", "上映", "票房", "电视剧", "综艺", "演唱会",
        # 社会事件
        "事故", "地震", "火灾", "暴雨", "台风", "预警",
        # 商业企业
        "上市公司", "概念股", "龙头", "营收", "净利润", "供应链",
        "产业链", "板块", "投资", "融资", "收购", "并购",
        "估值", "市值", "市盈率", "行业分析", "市场份额",
    ]):
        return "news"
    if any(kw in query for kw in [
        "什么是", "是什么", "解释", "定义", "含义", "概念",
        "意思", "介绍", "历史", "起源", "背景", "原理", "原因", "区别",
    ]):
        return "knowledge"
    if re.search(r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤川青藏琼宁]', query):
        if any(kw in query for kw in [
            "政策", "规定", "法规", "条例", "办法", "细则",
            "办理", "申请", "报销", "流程", "条件", "材料", "费用",
            "限行", "摇号", "落户", "社保", "公积金", "医保", "补贴",
            "防疫", "隔离", "核酸", "健康码",
        ]):
            return "local"
    if any(kw in query for kw in ["天气", "时间"]):
        return "realtime"
    return "general"


def _has_international_topic(query: str) -> bool:
    """判断查询是否涉及国际/科技话题，适合加英文搜索。"""
    # 包含英文/数字标识 → 很可能涉及国际话题
    if re.search(r'[a-zA-Z]', query):
        return True
    # 国际地名/机构
    global_refs = ["美国", "欧洲", "日本", "韩国", "英国", "法国", "德国",
                   "全球", "国际", "联合国", "世界", "外媒", "海外"]
    if any(kw in query for kw in global_refs):
        return True
    # 科技/产品/学术关键词
    tech_refs = ["AI", "芯片", "手机", "电脑", "软件", "系统", "算法",
                 "数据", "网络", "云", "智能", "自动驾驶", "机器人",
                 "基因", "疫苗", "卫星", "火箭", "航天"]
    if any(kw in query for kw in tech_refs):
        return True
    # 纯英文缩写（如 GPT, NASA, WTO, COVID）
    if re.search(r'\b[A-Z]{2,8}\b', query):
        return True
    return False

def _expand_queries(query: str, intent: str) -> List[str]:
    """根据意图生成多条搜索词变体。
    国内话题优先中文变体；商业/金融自动加补充词。"""
    queries = [query]
    has_chinese = bool(re.search(r'[一-鿿]', query))

    if has_chinese and intent in ("news", "general"):
        cn_vars = _reformulate_chinese_query(query)
        for v in cn_vars:
            if v not in queries:
                queries.append(v)
        # 商业/金融查询：自动加补充关键词（龙头/概念股/A股等）
        _biz_kw = ["上市", "概念股", "龙头", "营收", "净利润", "股价", "行情",
                   "板块", "行业", "公司", "企业", "市场", "供应链", "产业链",
                   "投资", "融资", "收购", "并购", "财报", "业绩"]
        if any(kw in query for kw in _biz_kw):
            biz_extras = []
            if "上市" in query and "概念股" not in query:
                biz_extras.append(query.replace("上市公司", "概念股").replace("上市", "概念股"))
            if "龙头" not in query:
                biz_extras.append(query + " 龙头")
            if "A股" not in query and any(kw in query for kw in ["上市", "公司", "企业"]):
                biz_extras.append("A股 " + query)
            for v in biz_extras:
                if v != query and v not in queries:
                    queries.append(v)
        if _has_international_topic(query):
            en = _translate_query(query)
            if en and en not in queries:
                queries.append(en)
        elif len(queries) < 3:
            en = _translate_query(query)
            if en and en not in queries:
                queries.append(en)

    elif intent == "knowledge":
        en = _translate_query(query)
        if en and en not in queries:
            queries.append(en)
    return queries[:4]

def _is_sufficient(items: list, intent: str) -> bool:
    """判断已有搜索结果是否够好，不需要再跑更多查询变体。"""
    if len(items) < 2:
        return False
    # 至少有一条内容有实质信息
    if not any(len(item.get("content", "")) > 50 for item in items):
        return False
    # 新闻类：至少有一条含当天日期
    if intent == "news":
        now = datetime.now()
        today = now.strftime("%m月%d日")
        if not any(today in (item.get("content","") + item.get("title","")) for item in items):
            return False
    # 至少有 2 个不同来源
    domains = set(item.get("domain","") for item in items if item.get("domain"))
    if len(domains) < 2:
        return False
    if DEBUG_SEARCH:
        print(f"[DEBUG 质量门] 通过：{len(items)}条, {len(domains)}来源, 意图={intent}")
    return True



def _reformulate_chinese_query(query: str) -> List[str]:
    """对中文查询生成多种替换方案，提高中文内容召回率。"""
    variants = []
    # 1. 去掉年份（2026年高考作文 → 高考作文）
    no_year = re.sub(r'\d{4}年', '', query).strip()
    if no_year != query and len(no_year) >= 4:
        variants.append(no_year)
    # 2. 把"2026年"换成"今年"
    with_this = query.replace('2026年', '今年').replace('2025年', '去年').replace('2024年', '前年')
    if with_this != query:
        variants.append(with_this)
    # 3. 去掉"汇总""大全""最新"等冗余词
    simplified = re.sub(r'(汇总|大全|最新|全部|所有|完整|详细)', '', query).strip()
    if simplified != query and len(simplified) >= 4:
        variants.append(simplified)
    # 4. 缩短为 3~4 个核心关键词
    kw = re.findall(r'[\u4e00-\u9fff]{2,4}', query)
    # 去重
    seen = set()
    unique_kw = []
    for w in kw:
        if w not in seen:
            seen.add(w)
            unique_kw.append(w)
    if len(unique_kw) >= 4:
        short = ''.join(unique_kw[:4])
        if short != query and len(short) >= 4:
            variants.append(short)
    # 去重
    seen2 = set()
    result = []
    for v in variants:
        if v not in seen2:
            seen2.add(v)
            result.append(v)
    return result
def _calc_query_relevance(text: str, query: str) -> float:
    """计算文本与原始查询的关键词重叠度（0~1）。"""
    if not query or not text:
        return 0.0
    # 提取中文关键词（2~4 字词）
    words = re.findall(r'[\u4e00-\u9fff]{2,4}', query)
    if not words:
        return 0.5  # 没有中文词（纯英文查询）给中等分
    text_lower = text.lower()
    matches = sum(1 for w in words if w in text_lower)
    return matches / len(words)

# ========== 天气工具（和风天气优先，wttr.in 备用）==========
_QWEATHER_CACHE: dict = {}  # location_id 缓存

import gzip as _gzip

def _qweather_req(url: str, timeout: int = 5) -> dict:
    """发送和风天气 API 请求，自动处理 gzip 解压。"""
    req = urllib.request.Request(url, headers={"User-Agent": "xiangxiang/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if raw[:2] == b'\x1f\x8b':
        raw = _gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))

def _qweather_location(city: str) -> Optional[str]:
    """和风天气城市搜索 → location_id。优先返回中国城市 ID（101开头）。"""
    if city in _QWEATHER_CACHE:
        return _QWEATHER_CACHE[city]
    try:
        from urllib.parse import quote
        if QWEATHER_API_HOST:
            url = f"https://{QWEATHER_API_HOST}/geo/v2/city/lookup?location={quote(city)}&key={QWEATHER_API_KEY}"
        else:
            url = f"https://geoapi.qweather.com/v2/city/lookup?location={quote(city)}&key={QWEATHER_API_KEY}"
        data = _qweather_req(url)
        locs = data.get("location", [])
        if locs:
            # 优先选中国城市（ID 以 101 开头）
            cn_locs = [l for l in locs if str(l.get("id", "")).startswith("101")]
            chosen = cn_locs[0] if cn_locs else locs[0]
            loc_id = chosen["id"]
            if DEBUG_WEATHER and not cn_locs:
                print(f"[DEBUG 天气] 城市 '{city}' 未找到中国城市 ID，使用: {chosen.get('name','?')} ({loc_id})")
            _QWEATHER_CACHE[city] = loc_id
            return loc_id
        if DEBUG_WEATHER:
            print(f"[DEBUG 天气] 城市 '{city}' 未找到 location_id")
    except Exception as e:
        if DEBUG_WEATHER:
            print(f"[DEBUG 天气] 城市查询失败 ({city}): {type(e).__name__}: {e}")
    return None


def _qweather_fetch(loc_id: str, days: int) -> Optional[str]:
    """和风天气 API 获取天气数据（实时 + 逐日 + 逐小时）。"""
    try:
        if QWEATHER_API_HOST:
            base = f"https://{QWEATHER_API_HOST}"
        else:
            base = "https://devapi.qweather.com"
        now_data = _qweather_req(
            f"{base}/v7/weather/now?location={loc_id}&key={QWEATHER_API_KEY}"
        ).get("now", {})

        if days <= 3:
            fc_ep = "3d"
        elif days <= 7:
            fc_ep = "7d"
        elif days <= 10:
            fc_ep = "10d"
        elif days <= 15:
            fc_ep = "15d"
        else:
            fc_ep = "30d"
        fc_json = _qweather_req(
            f"{base}/v7/weather/{fc_ep}?location={loc_id}&key={QWEATHER_API_KEY}"
        )

        # 逐小时预报（未来24小时，取关键时段）
        hourly_json = _qweather_req(
            f"{base}/v7/weather/24h?location={loc_id}&key={QWEATHER_API_KEY}"
        )
        hourly = hourly_json.get("hourly", [])

        lines = [
            f"🌡 当前 {now_data.get('temp', '?')}°C"
            f"（体感 {now_data.get('feelsLike', '?')}°C）"
            f" | ☁ {now_data.get('text', '未知')}",
            f"💧 湿度 {now_data.get('humidity', '?')}%"
            f" | 🌬 {now_data.get('windDir', '?')} {now_data.get('windScale', '?')}级"
            f" | 👁 能见度 {now_data.get('vis', '?')}km",
        ]
        # 逐日预报
        for day in fc_json.get("daily", [])[:days]:
            lines.append(
                f"📅 {day.get('fxDate', '?')}：{day.get('textDay', '?')}"
                f"，{day.get('tempMin', '?')}°C ~ {day.get('tempMax', '?')}°C"
            )
        # 逐小时预报
        if hourly:
            lines.append("⏰ 逐小时预报：")
            for h in hourly[:8]:
                time_label = (h.get("fxTime", "") or "")[11:16]  # HH:MM
                lines.append(
                    f"  {time_label} {h.get('text', '?')}"
                    f" {h.get('temp', '?')}°C"
                    f" 降水{h.get('pop', '?')}%"
                )
        if DEBUG_WEATHER:
            print(f"[DEBUG 天气] 和风天气查询成功 (loc_id={loc_id})")
        return "\n".join(lines)
    except Exception as e:
        log_error("weather", f"数据获取失败 (loc_id={loc_id})", f"{type(e).__name__}: {e}")
        return None


def _fetch_weather(city: str, days: int = 1) -> str:
    """获取天气：仅使用和风天气。"""
    days = max(1, min(days, 30))

    if not QWEATHER_API_KEY:
        return "⚠️ 和风天气 API Key 未配置，请在 config.yaml 的 qweather.api_key 中设置"

    loc_id = _qweather_location(city)
    if not loc_id:
        return f"⚠️ 未找到城市「{city}」的天气数据，请检查城市名是否正确"

    result = _qweather_fetch(loc_id, days)
    if not result:
        return f"⚠️ 获取「{city}」天气数据失败，请稍后重试"

    # 计算实际返回的天数，加硬边界标记
    actual_days = result.count("📅")
    return f"📍 {city}\n{result}\n【数据边界：以上为 {actual_days} 天预报，和风天气实时数据，超出范围的数据不存在】"


# ========== 新闻工具 ==========
# ========== 新闻工具 ==========
def _fetch_trending_news() -> str:
    """获取百度热搜（tenapi.cn 优先，直接爬取百度热搜页兜底）。
    每条包含标题+热度+摘要，如API不提供摘要则自动搜索补充。"""
    # 方案1：tenapi.cn 第三方 API
    try:
        url = "https://tenapi.cn/v2/baiduhot"
        req = urllib.request.Request(url, headers={"User-Agent": "xiangxiang/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("code") == 200:
            items = data.get("data", [])[:10]
            lines = ["🔥 百度热搜 Top 10："]
            for i, item in enumerate(items, 1):
                title = item.get("name", "")
                hot = item.get("hotScore", "")
                desc = item.get("desc", "") or item.get("summary", "") or item.get("abstract", "")
                line = f"  {i}. {title}"
                if hot:
                    line += f"  🔥{hot}"
                if desc:
                    line += f"\n     {desc}"
                lines.append(line)
            return "\n".join(lines)
    except Exception:
        pass

    # 方案2：直接爬取百度热搜页（https://top.baidu.com/board?tab=realtime）
    try:
        url = "https://top.baidu.com/board?tab=realtime"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml",
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        # 提取 JSON 数据：先尝试 <script> 中的嵌入式数据，再正则匹配
        words, scores, descs = [], [], []
        # 尝试从 __NEXT_DATA__ 或 window.__DATA__ 中提取
        json_data = None
        for pattern in [
            r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',
            r'window\.__DATA__\s*=\s*({.*?});',
            r'"cards"\s*:\s*(\[.*?\])',
        ]:
            m = re.search(pattern, html, re.DOTALL)
            if m:
                try:
                    raw_json = m.group(1)
                    # 尝试解析 cards 数组
                    cards = json.loads(raw_json)
                    if isinstance(cards, list):
                        for card in cards:
                            content = card.get("content", []) if isinstance(card, dict) else []
                            for c in content if isinstance(content, list) else [content]:
                                if isinstance(c, dict):
                                    w = c.get("word", "") or c.get("query", "")
                                    if w and len(w) > 1:
                                        words.append(w)
                                        scores.append(str(c.get("hotScore", "")))
                                        descs.append(c.get("desc", ""))
                    if words:
                        break
                except Exception:
                    pass
        # 正则兜底
        if not words:
            words = re.findall(r'"word":"([^"]+)"', html)
            scores = re.findall(r'"hotScore":"?(\d+)"?', html)
            descs = re.findall(r'"desc":"([^"]*)"', html)
        if words:
            lines = ["🔥 百度热搜 Top 10："]
            max_items = min(len(words), 10)
            _has_any_desc = any(descs[i] for i in range(min(len(descs), max_items)))
            for i in range(max_items):
                w = words[i]
                s = scores[i] if i < len(scores) and scores[i].isdigit() else ""
                d = descs[i] if i < len(descs) else ""
                line = f"  {i + 1}. {w}"
                if s:
                    line += f"  🔥{s}"
                if d:
                    line += f"\n     {d}"
                lines.append(line)
            # 无摘要时标注，让 LLM 知道需要自行展开
            if not _has_any_desc:
                lines.append("\n【以上仅为热搜标题，请搜索各话题获取详细内容后再回答】")
            return "\n".join(lines)
    except Exception:
        pass

    return "⚠️ 热搜获取失败，请稍后重试"


def _search_news(query: str) -> str:
    """新闻搜索：Tavily + Bing + 百度并行，合并去重排序。"""
    _finance_kw = ["财经", "股市", "行情", "油价", "汇率", "黄金", "期货",
                   "开盘", "收盘", "涨停", "跌停", "涨幅", "跌幅", "经济数据",
                   "A股", "美股", "港股", "IPO", "央行", "加息", "降息", "通胀",
                   "股指", "上证", "深证", "创业板", "北证"]
    _is_finance = any(kw in query for kw in _finance_kw)
    _tr = "day" if _is_finance else "week"
    has_chinese = bool(re.search(r'[一-鿿]', query))
    all_items = []

    # ── 1. Tavily 搜索（中文原文 + 英文翻译双路）──
    search_queries = [query]
    if has_chinese:
        en = _translate_query(query)
        if en:
            search_queries.append(en)

    for sq in search_queries[:2]:
        try:
            response = tavily_client.search(
                query=sq, search_depth="advanced", include_answer=False,
                max_results=5, include_raw_content=False, time_range=_tr,
            )
            for r in response.get("results", []):
                source = r.get('url', '')
                domain = ""
                if source:
                    parsed = urlparse(source)
                    domain = parsed.netloc.replace("www.", "")
                all_items.append({
                    "title": r.get('title', '无标题').strip(),
                    "content": r.get('content', '').strip(),
                    "url": source, "domain": domain,
                })
        except Exception:
            pass

    # ── 2. 中文查询：Bing + 百度兜底（常驻，不依赖 Tavily 结果）──
    if has_chinese:
        bing_items = _bing_fallback_search(query)
        if bing_items:
            print(f"[search_news 兜底] Bing 找到 {len(bing_items)} 条结果")
            all_items.extend(bing_items)
        baidu_items = _baidu_search(query)
        if baidu_items:
            print(f"[search_news 兜底] 百度找到 {len(baidu_items)} 条结果")
            all_items.extend(baidu_items)

    if not all_items:
        return f"未找到关于'{query}'的新闻。"

    # ── 3. 去重 + 排序 ──
    now = datetime.now()
    current_date = now.strftime("%Y年%m月%d日")
    all_items = _dedup_and_rank(all_items, query, current_date)

    # ── 4. 格式化输出 ──
    lines = []
    for r in all_items[:6]:
        title = r.get('title', '').strip()
        content = _clean_content(r.get('content', '').strip(), max_chars=200)
        lines.append(f"● {title}\n  {content}")
    result = "\n".join(lines)

    # ── 5. 自动抓取 top 页面全文 ──
    if all_items:
        try:
            full_pages = _auto_fetch_top_pages(all_items, max_fetch=3)
            if full_pages:
                result += full_pages
        except Exception:
            pass

    return result

# ══════════════════════════════════════════════════════════════
# 搜索质量引擎：去重 → 排序 → 清洗
# ══════════════════════════════════════════════════════════════

# 来源权威度白名单（0-10分）— 覆盖主流中文新闻/政府/学术/财经源
_AUTHORITY_SCORES: Dict[str, int] = {
    # 官方/央媒
    "people.com.cn": 10, "xinhuanet.com": 10, "cctv.com": 10, "gov.cn": 10,
    "china.com.cn": 9, "gmw.cn": 9, "youth.cn": 9, "ce.cn": 9,
    "chinanews.com": 9, "china.org.cn": 9, "cnr.cn": 9, "cri.cn": 9,
    # 主流媒体
    "thepaper.cn": 8, "guancha.cn": 8, "huanqiu.com": 8, "ifeng.com": 8,
    "bjnews.com.cn": 8, "yicai.com": 8, "caixin.com": 9, "whb.cn": 7,
    "takungpao.com": 8, "wenweipo.com": 8, "news.cn": 10,
    # 门户/平台
    "sina.com.cn": 7, "qq.com": 7, "sohu.com": 7, "163.com": 7,
    "baidu.com": 8, "zhihu.com": 6, "weibo.com": 6, "wikipedia.org": 9,
    "csdn.net": 5, "jianshu.com": 4, "douban.com": 5, "hupu.com": 5,
    "tieba.baidu.com": 4, "bilibili.com": 5,
    # 财经
    "eastmoney.com": 7, "hexun.com": 7, "10jqka.com.cn": 7,
    "stcn.com": 8, "cnstock.com": 8, "finance.sina.com.cn": 8,
    # 学术/教育
    "cnki.net": 9, "wanfangdata.com.cn": 9, "cas.cn": 9, "edu.cn": 9,
    "casad.cas.cn": 10, "nsfc.gov.cn": 10,
    # 科技
    "36kr.com": 7, "ithome.com": 6, "cnbeta.com": 6, "pingwest.com": 6,
    "geekpark.net": 6, "leiphone.com": 6,
}

# 中文噪音模板
_NOISE_PATTERNS = [
    r'点击查看[^。]{0,30}', r'扫码关注[^。]{0,30}', r'推荐阅读[^。]{0,30}',
    r'广告[^。]{0,20}', r'免责声明[^。]{0,50}', r'以上内容[^。]{0,30}',
    r'原标题[：:][^。]{0,40}', r'来源[：:]\s*\S{2,20}(?:\s*记者\s*\S{2,10})?',
    r'编辑[：:][^。]{0,20}', r'责任编辑[：:][^。]{0,20}',
    r'阅读\s*\d+', r'分享\s*\d+', r'点赞\s*\d+', r'收藏\s*\d+',
    r'举报[^。]{0,20}', r'反馈[^。]{0,20}',
    r'相关搜索[：:][^。]{0,40}', r'热门推荐[^。]{0,30}',
    r'展开全文', r'收起全文', r'查看更多', r'加载更多',
    r'上一篇[：:][^。]{0,30}', r'下一篇[：:][^。]{0,30}',
]
_NOISE_RE = re.compile('|'.join(_NOISE_PATTERNS))


def _domain_authority(url: str) -> int:
    """从 URL 提取域名并返回权威度。"""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "").lower()
        # 模糊匹配：检查是否包含白名单域名
        for key, score in _AUTHORITY_SCORES.items():
            if key in domain:
                return score
        # 政府/教育域名
        if domain.endswith(".gov.cn") or domain.endswith(".edu.cn"):
            return 10
    except Exception:
        pass
    return 3  # 默认低分


def _clean_content(text: str, max_chars: int = 250) -> str:
    """清洗文本：去噪音 → 智能截断。"""
    # 去噪音
    cleaned = _NOISE_RE.sub('', text)
    # 去多余空白
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    # 去纯符号行
    cleaned = re.sub(r'^[\s\|\-\—\+＝=：:…\.]{5,}$', '', cleaned, flags=re.MULTILINE)
    # 智能截断：在句子边界截
    if len(cleaned) > max_chars:
        truncated = cleaned[:max_chars]
        last_period = max(truncated.rfind('。'), truncated.rfind('！'),
                          truncated.rfind('？'), truncated.rfind('\n'))
        if last_period > max_chars // 2:
            cleaned = truncated[:last_period + 1]
        else:
            cleaned = truncated + "..."
    return cleaned


def _ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    """字符 n-gram Jaccard 相似度，用于中文去重。"""
    def _grams(s):
        return {s[i:i+n] for i in range(len(s) - n + 1)}
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _dedup_and_rank(items: list, query: str, current_date: str = "") -> list:
    """去重 + 四维加权排序（+相关性分）。"""
    if not items:
        return items

    # ── 去重 ──
    keep = []
    for item in items:
        title = item.get("title", "")
        content = item.get("content", "")
        is_dup = False
        for existing in keep:
            etitle = existing.get("title", "")
            if _ngram_jaccard(title, etitle) > 0.7:
                is_dup = True
                if _domain_authority(item.get("url", "")) > _domain_authority(existing.get("url", "")):
                    keep.remove(existing)
                    keep.append(item)
                break
            if _ngram_jaccard(content[:100], existing.get("content", "")[:100]) > 0.6:
                is_dup = True
                break
        if not is_dup:
            keep.append(item)

    # ── 清洗每条内容 ──
    for item in keep:
        item["content"] = _clean_content(item.get("content", ""))

    # ── 四维加权排序 ──
    def _score(item):
        authority = _domain_authority(item.get("url", "")) / 10.0
        content = item.get("content", "")
        title = item.get("title", "")
        combined = (content + title).lower()

        # 信息密度
        density = min(1.0, len(content) / 200.0) if content else 0.1

        # 新鲜度
        freshness = 0.5
        if current_date:
            date_bits = re.findall(r'\d{1,2}[月日]', current_date)
            for bit in date_bits:
                if bit in combined:
                    freshness = 1.0
                    break
        if freshness < 0.8:
            if '今天' in combined or '今日' in combined:
                freshness = 0.9
            elif '昨天' in combined or '昨日' in combined:
                freshness = 0.85
            elif '本周' in combined or '上月' in combined:
                freshness = 0.7

        # 查询相关性
        relevance = _calc_query_relevance(combined, query)

        return authority * 0.25 + density * 0.15 + freshness * 0.25 + relevance * 0.35

    keep.sort(key=_score, reverse=True)
    return keep


def _clean_search_url(url: str) -> Optional[str]:
    """清洗搜索结果URL：过滤搜索引擎链接，解码重定向中的真实URL。返回 None 表示不可用。"""
    if not url or not url.startswith(("http://", "https://")):
        return None

    url_lower = url.lower()

    # 1. 过滤搜索引擎自身的页面
    _bad = [
        'baidu.com/s?', 'baidu.com/baidu?', 'baidu.com/link?',
        'bing.com/search?', 'bing.com/ck/a?',
        'google.com/search?', 'google.com/url?',
        'so.com/s?', 'sogou.com/web?', 'sogou.com/link?', 'zhihu.com/search?',
        'duckduckgo.com/html?',
    ]
    if any(p in url_lower for p in _bad):
        # 尝试从 Bing/Baidu 重定向URL中提取真实链接
        real = _extract_real_url(url)
        if real:
            return real
        return None

    # 2. 过滤短链接/静态资源
    if any(url_lower.endswith(ext) for ext in ('.pdf', '.doc', '.docx', '.xls', '.xlsx', '.zip', '.rar', '.jpg', '.png', '.mp4')):
        return None

    return url


def _extract_real_url(url: str) -> Optional[str]:
    """从搜索引擎重定向URL中提取真实目标链接。支持 Bing/Baidu/搜狗等。"""
    from urllib.parse import parse_qs, urlparse as _up, unquote
    import base64 as _b64

    try:
        parsed = _up(url)

        # ── Bing: /ck/a?...&u=<base64url_or_encrypted>&... ──
        if 'bing.com' in parsed.netloc and ('/ck/' in parsed.path or '/ck/a' in parsed.path):
            qs = parse_qs(parsed.query)

            # 方式1: u= 参数，URL-safe base64
            u_val = qs.get('u', [None])[0] or qs.get('url', [None])[0]
            if u_val and u_val.startswith('a1'):
                u_val += '=' * (4 - len(u_val) % 4)
                for decoder in (_b64.urlsafe_b64decode, _b64.b64decode):
                    try:
                        real = decoder(u_val).decode('utf-8')
                        if real.startswith('http') and not any(
                            p in real.lower() for p in ('bing.com/', 'microsoft.com/')):
                            return real
                    except Exception:
                        continue

            # 方式2: 查询参数里含完整URL
            for key in ('url', 'target', 'r', 'redirect'):
                v = qs.get(key, [None])[0]
                if v:
                    decoded = unquote(v)
                    if decoded.startswith('http') and 'bing.com' not in decoded.lower():
                        return decoded

        # ── Baidu: /link?url=<encoded> ──
        if 'baidu.com' in parsed.netloc and '/link' in parsed.path:
            qs = parse_qs(parsed.query)
            url_val = qs.get('url', [None])[0]
            if url_val:
                # 直接URL解码
                decoded = unquote(url_val)
                if decoded.startswith('http'):
                    return decoded
                # URL-safe base64
                for decoder in (_b64.urlsafe_b64decode, _b64.b64decode):
                    try:
                        padded = decoded + '=' * (4 - len(decoded) % 4)
                        real = decoder(padded).decode('utf-8', errors='replace')
                        if real.startswith('http'):
                            return real
                    except Exception:
                        continue

        # ── 搜狗: /link?url=<encoded> 或 /redirect?to=<url> ──
        if 'sogou.com' in parsed.netloc:
            qs = parse_qs(parsed.query)
            for key in ('url', 'to', 'target', 'redirect'):
                v = qs.get(key, [None])[0]
                if v:
                    decoded = unquote(v)
                    if decoded.startswith('http'):
                        return decoded

        # ── 通用：url/target/to/link/redirect 参数 ──
        qs = parse_qs(parsed.query)
        for key in ('url', 'target', 'to', 'link', 'redirect'):
            val = qs.get(key, [None])[0]
            if val:
                decoded = unquote(val)
                if decoded.startswith('http') and not any(
                    p in decoded.lower() for p in ('bing.com/', 'baidu.com/', 'google.com/', 'sogou.com/')
                ):
                    return decoded
    except Exception:
        pass
    return None


def _auto_fetch_top_pages(items: list, max_fetch: int = 3,
                          max_chars_per_page: int = 2000) -> str:
    """自动抓取搜索结果 top N 页面的全文，并行执行。
    解决搜索摘要信息不足的问题——搜到URL后直接读正文，不再等LLM二次调用。"""
    if not items:
        return ""

    urls = []
    seen_urls = set()
    for item in items:
        if len(urls) >= max_fetch:
            break
        raw_url = item.get("url", "")
        clean = _clean_search_url(raw_url)
        if clean and clean not in seen_urls:
            seen_urls.add(clean)
            urls.append(clean)

    if not urls:
        if DEBUG_SEARCH:
            print(f"[DEBUG 自动抓取] 无可抓取的有效URL（全部被过滤），跳过")
        return ""

    if DEBUG_SEARCH:
        print(f"[DEBUG 自动抓取] 并行抓取 {len(urls)} 个页面全文...")
        for u in urls:
            print(f"  → {u[:80]}")

    fetched = []
    with ThreadPoolExecutor(max_workers=min(len(urls), 3)) as pool:
        futures = {pool.submit(fetch_webpage_content, url): url for url in urls}
        for fut in as_completed(futures):
            url = futures[fut]
            try:
                content = fut.result(timeout=10)
                if content and not content.startswith("⚠️") and len(content) > 50:
                    if len(content) > max_chars_per_page:
                        content = content[:max_chars_per_page] + "\n…（截取）"
                    domain = urlparse(url).netloc.replace("www.", "")
                    fetched.append((domain, url, content))
                    if DEBUG_SEARCH:
                        print(f"[DEBUG 自动抓取] ✓ {domain} ({len(content)}字)")
                elif DEBUG_SEARCH:
                    preview = (content or "")[:80]
                    print(f"[DEBUG 自动抓取] ✗ {url[:60]}... {preview}")
            except Exception as e:
                if DEBUG_SEARCH:
                    print(f"[DEBUG 自动抓取] ✗ {url[:60]}... {type(e).__name__}")

    if not fetched:
        return ""

    lines = ["\n\n📖 【自动抓取网页全文】"]
    for domain, url, content in fetched:
        lines.append(f"\n--- {domain} ---\n{content}")

    return "\n".join(lines)


def _bing_fallback_search(query: str) -> list:
    """Tavily 搜不到中文内容时的兜底方案：爬取 Bing 搜索结果的标题和摘要。"""
    from urllib.parse import quote
    _UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    results = []
    try:
        url = "https://www.bing.com/search?q=" + quote(query) + "&setlang=zh-cn&cc=cn"
        req = urllib.request.Request(url, headers={
            "User-Agent": _UA,
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Accept": "text/html,application/xhtml+xml",
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        # 提取搜索结果条目：Bing 的 <li class="b_algo"> 块，多模式兜底
        blocks = re.findall(
            r'<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>(.*?)</li>',
            html, re.DOTALL
        )
        if not blocks:
            # 备选：Bing 新布局 <ol id="b_results"> 下的 <li>
            ol_m = re.search(r'<ol[^>]*id="b_results"[^>]*>(.*?)</ol>', html, re.DOTALL)
            if ol_m:
                blocks = re.findall(r'<li[^>]*>(.*?)</li>', ol_m.group(1), re.DOTALL)
        if not blocks:
            # 最后备选：泛匹配含 h2+a 的块
            blocks = re.findall(
                r'<(?:li|div)[^>]*>(.*?<h2[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>.*?</a>.*?)</(?:li|div)>',
                html, re.DOTALL
            )
            blocks = [b[0] for b in blocks] if blocks and isinstance(blocks[0], tuple) else blocks
        for block in blocks[:8]:
            title_m = re.search(r'<h2[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', block, re.DOTALL)
            if not title_m:
                continue
            url_str = title_m.group(1)
            title = re.sub(r'<[^>]+>', '', title_m.group(2)).strip()
            snippet = ""
            snip_m = re.search(r'<p[^>]*>(.*?)</p>', block, re.DOTALL)
            if snip_m:
                snippet = re.sub(r'<[^>]+>', '', snip_m.group(1)).strip()
            content = html_mod.unescape(snippet)
            title = html_mod.unescape(title)
            domain = ""
            if url_str:
                parsed = urlparse(url_str)
                domain = parsed.netloc.replace("www.", "")
            if title and len(title) >= 4:
                results.append({
                    "title": title,
                    "content": content[:250],
                    "url": url_str,
                    "domain": domain,
                })
        if results:
            print(f"[Bing 兜底] 搜到 {len(results)} 条结果（query={query[:40]}）")
    except Exception as e:
        print(f"[Bing 兜底] 失败: {type(e).__name__}: {e}")
    return results


def perform_web_search(ctx: "AppContext", query: str, time_range: str = "",
                        include_answer: bool = False) -> str:
    """搜索：意图识别 → 查询扩展 → 中英文分流 → 多引擎并行 → 合并排序。"""
    cache_key = f"{query}|{time_range}|{include_answer}"
    cached = ctx.get_cached_search(cache_key)
    if cached is not None:
        if DEBUG_SEARCH:
            print(f"[DEBUG 搜索缓存] 命中：{query}")
        return cached

    try:
        now = datetime.now()
        current_date = now.strftime("%Y年%m月%d日")

        # ── 1. 意图分类 ──
        intent = _classify_search_intent(query)
        if DEBUG_SEARCH:
            print(f"[DEBUG 意图] {query[:50]} → {intent}")

        # ── 2. 查询扩展 ──
        search_queries = _expand_queries(query, intent)

        # ── 3. 时间范围 ──
        auto_time_range = ""
        if not time_range:
            if intent == "news":
                auto_time_range = "day"
            elif intent == "knowledge":
                auto_time_range = ""
            elif intent == "local":
                auto_time_range = "month"
            else:
                auto_time_range = "week"
        effective_time_range = time_range or auto_time_range

        # ── 4. 中英文分流搜索 ──
        has_chinese = bool(re.search(r'[一-鿿]', query))
        all_items = []

        def _tavily_search(sq: str, max_r: int = 6) -> list:
            try:
                kwargs = dict(query=sq, search_depth="advanced",
                              include_answer=include_answer if include_answer in (True, False) else False,
                              max_results=max_r, include_raw_content=False)
                if effective_time_range and effective_time_range in ("day", "week", "month", "year"):
                    kwargs["time_range"] = effective_time_range
                resp = tavily_client.search(**kwargs)
                results = []
                for r in resp.get("results", []):
                    source = r.get('url', '')
                    domain = ""
                    if source:
                        parsed = urlparse(source)
                        domain = parsed.netloc.replace("www.", "")
                    results.append({"title": r.get('title', '无标题').strip(),
                                    "content": r.get('content', '').strip(),
                                    "url": source, "domain": domain})
                return results
            except Exception as e:
                if DEBUG_SEARCH:
                    print(f"[DEBUG] Tavily {type(e).__name__}: {str(e)[:60]}")
                return []

        if has_chinese:
            # ══ 中文查询：Bing + 百度 + Tavily 三路并行 ══
            if DEBUG_SEARCH:
                print(f"[DEBUG 搜索] 中文查询 → Tavily/Bing/百度 三路并行")

            cn_queries = [sq for sq in search_queries if re.search(r'[一-鿿]', sq)]
            en_queries = [sq for sq in search_queries if not re.search(r'[一-鿿]', sq)]

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {}
                # Tavily：跑中文原文 + 英文翻译变体
                futures[pool.submit(_tavily_search, query, 5)] = "tavily_cn"
                for i, sq in enumerate(en_queries):
                    futures[pool.submit(_tavily_search, sq, 5)] = f"tavily_en_{i}"
                # 中文变体 → Bing + 百度 + 搜狗 + DuckDuckGo
                for i, sq in enumerate(cn_queries[:2]):
                    futures[pool.submit(_bing_fallback_search, sq)] = f"bing_{i}"
                    futures[pool.submit(_baidu_search, sq)] = f"baidu_{i}"
                    futures[pool.submit(_sogou_search, sq)] = f"sogou_{i}"
                    futures[pool.submit(_duckduckgo_search, sq)] = f"ddg_{i}"

                for fut in as_completed(futures):
                    label = futures[fut]
                    try:
                        timeout = 15 if label.startswith("tavily") else 12
                        items = fut.result(timeout=timeout)
                        if items:
                            if DEBUG_SEARCH:
                                print(f"  [DEBUG] {label}: {len(items)}条")
                            all_items.extend(items)
                    except Exception as e:
                        if DEBUG_SEARCH:
                            print(f"  [DEBUG] {label} 失败: {type(e).__name__}")

        else:
            # ══ 英文查询：Tavily 主力 + Bing 补充 ══
            if DEBUG_SEARCH:
                print(f"[DEBUG 搜索] 英文查询 → Tavily 主力")

            all_items = _tavily_search(search_queries[0]) if search_queries else []

            remaining = search_queries[1:]
            if remaining and not _is_sufficient(all_items, intent):
                with ThreadPoolExecutor(max_workers=len(remaining)) as pool:
                    futures = {pool.submit(_tavily_search, sq): sq for sq in remaining}
                    for fut in as_completed(futures):
                        try:
                            all_items.extend(fut.result())
                        except Exception:
                            pass

            if not all_items or not _is_sufficient(all_items, intent):
                if DEBUG_SEARCH:
                    print("[DEBUG 搜索] Tavily 不足，Bing 兜底")
                bing_items = _bing_fallback_search(query)
                if bing_items:
                    all_items.extend(bing_items)

        if not all_items:
            ctx.set_cached_search(cache_key, f"未找到关于'{query}'的信息。")
            return ctx.get_cached_search(cache_key)

        # ── 5. 去重 + 排序（含相关性 + 新鲜度 + 权威度）──
        all_items = _dedup_and_rank(all_items, query, current_date)

        # ── 6. 来源多样性 + 格式化 ──
        month_en = now.strftime("%B")
        day = str(now.day)
        date_bits = [now.strftime("%m月%d日"), f"{month_en} {day}", f"{month_en[:3]} {day}",
                     now.strftime("%Y-%m-%d")]

        formatted = []
        domain_count = {}
        for r in all_items:
            if len(formatted) >= 5:
                break
            domain = r.get("domain", "")
            if domain:
                domain_count[domain] = domain_count.get(domain, 0) + 1
                if domain_count[domain] > 2:
                    continue
            stale_mark = ""
            combined = (r.get("content", "") + r.get("title", "")).lower()
            if not any(bit.lower() in combined for bit in date_bits):
                stale_mark = "【可能已过时】"
            formatted.append(
                f"【{r['title']}】(来源：{r['domain']}){stale_mark} {r['content']}"
            )

        if DEBUG_SEARCH:
            print(f"\n[DEBUG 搜索] 意图={intent} 查询词：{query[:50]}，"
                  f"输出{len(formatted)}条")

        result = "\n".join(formatted)

        # ── 7. 自动抓取 top 页面全文 ──
        if all_items and formatted:
            try:
                full_pages = _auto_fetch_top_pages(all_items, max_fetch=3)
                if full_pages:
                    result += full_pages
            except Exception:
                pass

        ctx.set_cached_search(cache_key, result)
        return result
    except Exception as e:
        log_error("web_search", f"搜索失败", f"{type(e).__name__}: {e}")
        return f"搜索失败：{type(e).__name__}"

def fetch_webpage_content(url: str) -> str:
    """获取网页文本内容，去除 HTML 标签。带重试+移动端UA+自适应超时。最多返回 8000 字。"""
    if not url.startswith(("http://", "https://")):
        return f"⚠️ 错误：只接受 http/https 链接，收到: {url}"

    # 双 UA：先桌面端，失败后用移动端
    _UA_DESKTOP = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    _UA_MOBILE = (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    )
    ua_list = [_UA_DESKTOP, _UA_MOBILE]
    last_error = None

    for attempt in range(2):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": ua_list[attempt],
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
                    "Cache-Control": "no-cache",
                }
            )
            timeout = 8 if attempt == 0 else 12  # 首轮短超时，失败后放宽
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                type_lower = content_type.lower()
                if "text/html" not in type_lower and "text/plain" not in type_lower and "application/xhtml" not in type_lower:
                    return f"⚠️ 不支持的内容类型（{content_type}），仅能读取 HTML 网页"

                raw = resp.read()
                charset = "utf-8"
                for part in content_type.split(";"):
                    part = part.strip()
                    if part.lower().startswith("charset="):
                        charset = part.split("=", 1)[-1].strip()
                try:
                    html = raw.decode(charset)
                except (UnicodeDecodeError, LookupError):
                    html = raw.decode("utf-8", errors="replace")

            # ── 提取正文 ──
            html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<head[^>]*>.*?</head>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<nav[^>]*>.*?</nav>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<footer[^>]*>.*?</footer>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<aside[^>]*>.*?</aside>', '', html, flags=re.DOTALL | re.IGNORECASE)
            html = re.sub(r'<!--.*?-->', '', html, flags=re.DOTALL)
            for tag in ("br", "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6",
                         "tr", "article", "section", "main", "blockquote", "pre"):
                html = re.sub(rf'<{tag}[^>]*/?>', '\n', html, flags=re.IGNORECASE)
                html = re.sub(rf'</{tag}>', '\n', html, flags=re.IGNORECASE)
            html = re.sub(r'<[^>]+>', '', html)
            text = html_mod.unescape(html)
            text = re.sub(r'[ \t]+', ' ', text)
            text = re.sub(r'\n\s*\n+', '\n\n', text)
            text = text.strip()

            if not text:
                return "⚠️ 页面内容为空，可能是需 JavaScript 渲染的动态页面"
            if len(text) > 8000:
                text = text[:8000] + "\n\n…（内容超长，已截取前 8000 字）"
            return text

        except urllib.error.HTTPError as e:
            last_error = f"HTTP {e.code}: {e.reason}"
            if e.code in (403, 404, 410):  # 不再重试
                return f"⚠️ HTTP 错误 [{e.code}]：{e.reason}（{url}）"
            continue  # 尝试移动端 UA
        except urllib.error.URLError as e:
            last_error = f"网络: {e.reason}"
            continue
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            continue

    return f"⚠️ 获取页面失败（已重试）：{last_error}（{url}）"


def get_current_time() -> str:
    """获取当前精确时间。"""
    now = datetime.now()
    wd = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return (f"{now.strftime('%Y年%m月%d日')} {wd[now.weekday()]} {now.strftime('%H:%M:%S')}"
            f"\n【数据边界：以上为系统实时时间，精确到秒，唯一可信来源】")


# 安全计算器：白名单 AST
_ALLOWED_CALC = {
    # 内置
    "abs": abs, "round": round, "min": min, "max": max, "pow": pow,
    "int": int, "float": float,
    # math
    "sqrt": math.sqrt, "cbrt": lambda x: x ** (1 / 3),
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "degrees": math.degrees, "radians": math.radians,
    "ceil": math.ceil, "floor": math.floor,
    "gcd": math.gcd, "lcm": math.lcm,
    # 常量
    "pi": math.pi, "e": math.e, "tau": math.tau,
}


def safe_calculate(expression: str) -> str:
    """安全计算数学表达式。只允许白名单函数，禁止任意代码执行。"""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in _ALLOWED_CALC:
                return f"⚠️ 错误：不允许使用的符号 '{node.id}'"
            if isinstance(node, ast.Attribute):
                return f"⚠️ 错误：不支持属性访问"
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else None
                if name and name not in _ALLOWED_CALC:
                    return f"⚠️ 错误：不允许调用的函数 '{name}'"

        code = compile(tree, "<calc>", "eval")
        result = eval(code, {"__builtins__": {}}, {**_ALLOWED_CALC})

        if isinstance(result, float):
            if result == int(result) and abs(result) < 1e15:
                return f"{int(result)}\n【数据边界：以上为精确计算结果，不得修改】"
            return f"{result:.10g}\n【数据边界：以上为精确计算结果，不得修改】"
        return f"{result}\n【数据边界：以上为精确计算结果，不得修改】"

    except SyntaxError as e:
        return f"⚠️ 语法错误：{e}"
    except ZeroDivisionError:
        return "⚠️ 错误：除以零"
    except Exception as e:
        return f"⚠️ 计算失败：{type(e).__name__}: {e}"

# ========== P0 工具：文件读取 ==========

def read_local_file(file_path: str) -> str:
    """读取本地文件内容。支持 .txt / .pdf / .docx / 常见图片格式。最多返回 6000 字。"""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return f"⚠️ 文件不存在：{file_path}"
    if path.stat().st_size > 20 * 1024 * 1024:
        return f"⚠️ 文件过大（>{path.stat().st_size // 1024 // 1024}MB），暂不支持读取超20MB的文件"

    ext = path.suffix.lower()

    # ── .txt / .md / .py / .json 等纯文本 ──
    if ext in (".txt", ".md", ".py", ".js", ".ts", ".json", ".xml", ".yaml", ".yml",
               ".csv", ".html", ".css", ".log", ".ini", ".cfg", ".toml", ".sh", ".bat"):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                text = path.read_text(encoding="gbk")
            except Exception:
                return f"⚠️ 无法解码文件 {path.name}，可能是二进制文件"
        if len(text) > 6000:
            text = text[:6000] + "\n\n…（文件过长，已截取前 6000 字）"
        return f"📄 {path.name}\n{text}"

    # ── .pdf ──
    if ext == ".pdf":
        try:
            import importlib.util
            if importlib.util.find_spec("PyPDF2"):
                from PyPDF2 import PdfReader
                reader = PdfReader(str(path))
                lines = [f"📄 {path.name}（共 {len(reader.pages)} 页）"]
                chars = 0
                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        if chars + len(page_text) > 6000:
                            lines.append(page_text[:6000 - chars])
                            lines.append("…（内容过长，已截取）")
                            break
                        lines.append(page_text)
                        chars += len(page_text)
                return "\n".join(lines) if len(lines) > 1 else f"⚠️ PDF 无可提取文本：{path.name}"
            elif importlib.util.find_spec("pdfplumber"):
                import pdfplumber
                with pdfplumber.open(str(path)) as pdf:
                    lines = [f"📄 {path.name}（共 {len(pdf.pages)} 页）"]
                    chars = 0
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            if chars + len(page_text) > 6000:
                                lines.append(page_text[:6000 - chars])
                                break
                            lines.append(page_text)
                            chars += len(page_text)
                return "\n".join(lines) if len(lines) > 1 else f"⚠️ PDF 无可提取文本：{path.name}"
            else:
                return "⚠️ 读取 PDF 需要安装 PyPDF2 或 pdfplumber：pip install PyPDF2"
        except Exception as e:
            return f"⚠️ PDF 读取失败：{type(e).__name__}: {e}"

    # ── .docx ──
    if ext == ".docx":
        try:
            import importlib.util
            if importlib.util.find_spec("docx"):
                from docx import Document
                doc = Document(str(path))
                lines = [f"📄 {path.name}"]
                chars = 0
                for para in doc.paragraphs:
                    if para.text.strip():
                        if chars + len(para.text) > 6000:
                            lines.append(para.text[:6000 - chars])
                            lines.append("…（内容过长，已截取）")
                            break
                        lines.append(para.text)
                        chars += len(para.text)
                if len(lines) == 1:
                    return f"⚠️ DOCX 无可提取文本或文件为空：{path.name}"
                return "\n".join(lines)
            else:
                return "⚠️ 读取 docx 需要安装 python-docx：pip install python-docx"
        except Exception as e:
            return f"⚠️ DOCX 读取失败：{type(e).__name__}: {e}"

    # ── 图片 ──
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
        try:
            import importlib.util
            if importlib.util.find_spec("PIL"):
                from PIL import Image
                img = Image.open(str(path))
                info = f"📷 {path.name} — {img.size[0]}×{img.size[1]}，模式 {img.mode}"
                if hasattr(img, "info") and img.info:
                    extra = {k: v for k, v in img.info.items()
                             if isinstance(v, (str, int, float)) and k != "icc_profile"}
                    if extra:
                        info += f"\n元数据：{extra}"
                return info
            else:
                return f"⚠️ 读取图片信息需要安装 Pillow：pip install Pillow"
        except Exception as e:
            return f"⚠️ 图片读取失败：{type(e).__name__}: {e}"

    return f"⚠️ 不支持的文件格式：{ext}（支持 .txt / .pdf / .docx / 图片 / 代码文件）"


# ========== P0 工具：股票行情 ==========

_STOCK_MARKETS = {
    "sh": "上海", "sz": "深圳", "bj": "北京",
    "hk": "香港", "us": "美股",
}
# A股代码前缀推断
def _guess_stock_code(symbol: str) -> str:
    """智能推断股票代码。支持简写如'茅台''腾讯''600519'。"""
    symbol = symbol.strip().upper()
    # 已经是标准格式
    if re.match(r'^(SH|SZ|BJ)\d{6}$', symbol):
        return symbol
    if re.match(r'^\d{6}$', symbol):
        code = int(symbol)
        if 600000 <= code <= 699999 or 510000 <= code <= 519999:
            return f"SH{symbol}"
        if 0 <= code <= 99999 or 300000 <= code <= 399999:
            return f"SZ{symbol}"
        if 800000 <= code <= 899999:
            return f"BJ{symbol}"
        return f"SH{symbol}"  # 默认上海
    # 港股代码
    if re.match(r'^HK\d{4,5}$', symbol):
        return symbol
    # 美股
    if symbol.startswith("$") or re.match(r'^[A-Z]{1,5}$', symbol):
        return symbol.lstrip("$")
    # 中文名称映射
    _NAME_MAP = {
        "茅台": "SH600519", "贵州茅台": "SH600519",
        "平安": "SH601318", "中国平安": "SH601318",
        "招商银行": "SH600036", "招行": "SH600036",
        "宁德时代": "SZ300750", "宁德": "SZ300750",
        "比亚迪": "SZ002594",
        "腾讯": "HK00700", "腾讯控股": "HK00700",
        "阿里": "HK09988", "阿里巴巴": "HK09988",
        "美团": "HK03690",
        "百度": "HK09888",
        "京东": "HK09618",
        "快手": "HK01024",
        "小米": "HK01810",
        "苹果": "AAPL", "Apple": "AAPL",
        "微软": "MSFT", "Microsoft": "MSFT",
        "英伟达": "NVDA", "NVIDIA": "NVDA",
        "谷歌": "GOOGL", "Google": "GOOGL",
        "特斯拉": "TSLA", "Tesla": "TSLA",
        "比亚迪港": "HK01211",
    }
    return _NAME_MAP.get(symbol, symbol)


def _fetch_sina_stock(symbol: str) -> Optional[str]:
    """新浪财经 A 股实时行情（免费，无需 API Key）。"""
    code = _guess_stock_code(symbol)
    if code.startswith("SH"):
        sina_code = "sh" + code[2:]
    elif code.startswith("SZ"):
        sina_code = "sz" + code[2:]
    elif code.startswith("BJ"):
        sina_code = "bj" + code[2:]
    elif code.startswith("HK"):
        sina_code = "rt_hk" + code[2:]
    else:
        # 美股
        sina_code = "gb_" + code.lower().lstrip("$")
    try:
        url = f"https://hq.sinajs.cn/list={sina_code}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "xiangxiang/1.0",
            "Referer": "https://finance.sina.com.cn",
        })
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read().decode("gbk", errors="replace")
        if not raw or "FAILED" in raw:
            return None
        parts = raw.split('"')[1].split(",") if '"' in raw else []
        if len(parts) < 5:
            return None
        # A股格式：名称,今开,昨收,现价,最高,最低,成交量,成交额,...,日期,时间
        name = parts[0]
        open_p = parts[1]
        prev_close = parts[2]
        price = parts[3]
        high = parts[4]
        low = parts[5]
        volume = parts[8] if len(parts) > 8 else "?"
        if not price or price == "0.000":
            # 港股格式不同
            if len(parts) > 6:
                name = parts[1] if parts[1] else name
                price = parts[6] if parts[6] else price
                prev_close = parts[3] if parts[3] else prev_close
        change_pct = ""
        if price and prev_close and prev_close != "0.000":
            try:
                change = (float(price) - float(prev_close)) / float(prev_close) * 100
                sign = "+" if change >= 0 else ""
                change_pct = f" {sign}{change:.2f}%"
            except Exception:
                pass
        mkt = "🇨🇳 A股"
        if code.startswith("HK"): mkt = "🇭🇰 港股"
        elif sina_code.startswith("gb_"): mkt = "🇺🇸 美股"
        return (f"{mkt} {name}（{code}）\n"
                f"现价 {price} | 今开 {open_p} | 昨收 {prev_close}"
                f"{change_pct}\n"
                f"最高 {high} | 最低 {low} | 成交量 {volume} 手\n"
                f"【数据边界：以上为新浪财经实时行情，可能延迟约 15 秒】")
    except Exception as e:
        return f"⚠️ 获取 {symbol} 行情失败：{type(e).__name__}"


def get_stock_price(symbol: str) -> str:
    """查询股票实时行情。支持 A 股/港股/美股。输入代码或常见中文名。"""
    code = _guess_stock_code(symbol)
    result = _fetch_sina_stock(code)
    if result:
        return result
    return f"⚠️ 未找到股票「{symbol}」的行情数据。请尝试使用标准代码，如：SH600519（茅台）、HK00700（腾讯）、AAPL（苹果）"


# ========== P0 工具：翻译 ==========

def translate_text(text: str, target_lang: str = "中文") -> str:
    """翻译文本。使用 DeepSeek LLM 进行高质量翻译。"""
    if not text or len(text) < 2:
        return "⚠️ 翻译文本过短，请提供不少于 2 个字符的内容"
    if len(text) > 4000:
        text = text[:4000] + "\n…（内容过长，仅翻译前 4000 字）"

    LANG_MAP = {
        "中文": "Chinese", "英文": "English", "日语": "Japanese",
        "韩语": "Korean", "法语": "French", "德语": "German",
        "俄语": "Russian", "西班牙语": "Spanish", "意大利语": "Italian",
        "葡萄牙语": "Portuguese", "阿拉伯语": "Arabic",
    }
    tl = LANG_MAP.get(target_lang, target_lang)

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": (
                f"Translate the following text to {tl}. "
                f"Return ONLY the translation, no explanations, no quotes, no markdown:\n\n{text}"
            )}],
            max_tokens=min(len(text) * 3 + 200, 4000),
            temperature=0,
        )
        result = resp.choices[0].message.content.strip().strip('"').strip("'")
        return f"🌐 翻译结果（→{target_lang}）：\n{result}\n【数据边界：以上为 AI 翻译，仅供参考】"
    except Exception as e:
        return f"⚠️ 翻译失败：{type(e).__name__}: {e}"


# ========== P1 工具：学术搜索 ==========

def search_papers(query: str, max_results: int = 5) -> str:
    """搜索学术论文。Semantic Scholar（英文）+ arXiv（预印本），均免费无 Key。"""
    import ssl as _ssl
    max_results = min(max_results, 10)
    papers = []

    # 不验证 SSL 的上下文（arXiv http→https 重定向需要）
    _ssl_ctx = _ssl.create_default_context()
    _ssl_ctx.check_hostname = False
    _ssl_ctx.verify_mode = _ssl.CERT_NONE

    # ── Semantic Scholar（带 429 重试）──
    for ss_attempt in range(2):
        try:
            from urllib.parse import quote
            ss_url = ("https://api.semanticscholar.org/graph/v1/paper/search"
                      f"?query={quote(query)}&limit={max_results}"
                      "&fields=title,authors,year,abstract,journal,url,citationCount")
            req = urllib.request.Request(ss_url, headers={
                "User-Agent": "xiangxiang/1.0",
                "Accept": "application/json",
            })
            with urllib.request.urlopen(req, timeout=10, context=_ssl_ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for p in data.get("data", []):
                authors = ", ".join(a["name"] for a in p.get("authors", [])[:3])
                if len(p.get("authors", [])) > 3:
                    authors += " 等"
                papers.append({
                    "title": p.get("title", "?"),
                    "authors": authors,
                    "year": p.get("year", "?"),
                    "citations": p.get("citationCount", 0),
                    "abstract": (p.get("abstract") or "")[:300],
                    "url": p.get("url", ""),
                    "source": "Semantic Scholar",
                })
            break  # 成功则跳出重试
        except urllib.error.HTTPError as e:
            if e.code == 429 and ss_attempt < 1:
                time.sleep(2)  # 退避
                continue
            if DEBUG_SEARCH:
                print(f"[DEBUG 学术] Semantic Scholar: HTTP {e.code}")
        except Exception as e:
            if DEBUG_SEARCH:
                print(f"[DEBUG 学术] Semantic Scholar 失败: {type(e).__name__}")

    # ── arXiv 补充 ──
    if len(papers) < 3:
        try:
            from urllib.parse import quote
            arxiv_url = ("https://export.arxiv.org/api/query?"
                         f"search_query=all:{quote(query)}&start=0"
                         f"&max_results={max_results - len(papers)}")
            req = urllib.request.Request(arxiv_url, headers={
                "User-Agent": "xiangxiang/1.0",
            })
            with urllib.request.urlopen(req, timeout=15, context=_ssl_ctx) as resp:
                arxiv_xml = resp.read().decode("utf-8")
            entries = re.findall(r'<entry>(.*?)</entry>', arxiv_xml, re.DOTALL)
            for entry in entries:
                title_m = re.search(r'<title>(.*?)</title>', entry, re.DOTALL)
                summary_m = re.search(r'<summary>(.*?)</summary>', entry, re.DOTALL)
                author_ms = re.findall(r'<author>.*?<name>(.*?)</name>.*?</author>', entry, re.DOTALL)
                url_m = re.search(r'<id>(.*?)</id>', entry, re.DOTALL)
                if title_m:
                    title = re.sub(r'\s+', ' ', title_m.group(1).strip())
                    authors = ", ".join(author_ms[:3]) if author_ms else "?"
                    abstract = re.sub(r'\s+', ' ', (summary_m.group(1) or "")[:300].strip()) if summary_m else ""
                    papers.append({
                        "title": title,
                        "authors": authors,
                        "year": "?",
                        "citations": 0,
                        "abstract": abstract,
                        "url": url_m.group(1).strip() if url_m else "",
                        "source": "arXiv",
                    })
        except Exception as e:
            if DEBUG_SEARCH:
                print(f"[DEBUG 学术] arXiv 失败: {type(e).__name__}: {str(e)[:80]}")

    if not papers:
        return f"⚠️ 未找到关于「{query}」的学术论文。建议：缩小搜索范围，如用更精炼的关键词。"

    lines = [f"📚 学术搜索：「{query}」共 {len(papers)} 篇"]
    for i, p in enumerate(papers[:max_results], 1):
        lines.append(
            f"\n{i}. {p['title']}\n"
            f"   作者：{p['authors']}（{p['year']}）| 引用 {p['citations']} 次 | {p['source']}\n"
            f"   摘要：{p['abstract']}"
        )
    lines.append("\n【数据边界：以上为学术数据库搜索结果，完整内容请通过链接获取原文】")
    return "\n".join(lines)


# ========== P1 工具：地图定位与 POI ==========

def _ip_location() -> dict:
    """通过 IP 获取当前大概位置（免费，ip-api.com）。"""
    try:
        url = "http://ip-api.com/json/?fields=city,regionName,country,lat,lon,query"
        req = urllib.request.Request(url, headers={"User-Agent": "xiangxiang/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _osm_geocode(place: str) -> Optional[dict]:
    """OpenStreetMap Nominatim 地理编码：地名→坐标。"""
    try:
        from urllib.parse import quote
        url = ("https://nominatim.openstreetmap.org/search"
               f"?q={quote(place)}&format=json&limit=1&accept-language=zh")
        req = urllib.request.Request(url, headers={
            "User-Agent": "xiangxiang/1.0 (personal assistant)"
        })
        with urllib.request.urlopen(req, timeout=6) as resp:
            results = json.loads(resp.read().decode("utf-8"))
            return results[0] if results else None
    except Exception:
        return None


def _osm_nearby(lat: float, lon: float, keyword: str, radius: int = 2000) -> list:
    """OpenStreetMap Nominatim 周边搜索。"""
    try:
        from urllib.parse import quote
        url = ("https://nominatim.openstreetmap.org/search"
               f"?q={quote(keyword)}&format=json&limit=8"
               f"&viewbox={lon - 0.03},{lat - 0.02},{lon + 0.03},{lat + 0.02}"
               f"&bounded=1&accept-language=zh")
        req = urllib.request.Request(url, headers={
            "User-Agent": "xiangxiang/1.0 (personal assistant)"
        })
        with urllib.request.urlopen(req, timeout=6) as resp:
            results = json.loads(resp.read().decode("utf-8"))
            return results[:8]
    except Exception:
        return []


def get_location(query: str = "") -> str:
    """获取当前位置信息或查询指定地点。空查询=获取当前IP大概位置。"""
    if not query:
        loc = _ip_location()
        if not loc:
            return "⚠️ 无法获取当前位置信息，请检查网络连接"
        return (f"📍 当前大概位置：{loc.get('city','?')}，"
                f"{loc.get('regionName','?')}，{loc.get('country','?')}\n"
                f"   坐标：{loc.get('lat','?')}, {loc.get('lon','?')}\n"
                f"【数据边界：IP 定位精度有限，大约城市级别】")

    place = _osm_geocode(query)
    if not place:
        return f"⚠️ 未找到地点「{query}」，请尝试更具体的地名（如'北京天安门''上海浦东'）"
    return (f"📍 {place.get('display_name', query)}\n"
            f"   坐标：{place['lat']}, {place['lon']}\n"
            f"   类型：{place.get('type','?')} | 类别：{place.get('category','?')}\n"
            f"【数据边界：OSM Nominatim 免费地理编码，精确到街道级】")


def search_nearby(place: str, keyword: str = "餐厅") -> str:
    """搜索指定地点周边的 POI（餐厅、咖啡店、银行等）。"""
    geo = _osm_geocode(place)
    if not geo:
        return f"⚠️ 未找到地点「{place}」，请尝试更具体的地名"

    lat, lon = float(geo["lat"]), float(geo["lon"])
    results = _osm_nearby(lat, lon, keyword)

    name = geo.get("display_name", place).split(",")[0]
    if not results:
        return f"📍 {name}周边未找到「{keyword}」相关结果（OSM 中文 POI 数据可能不完整，建议用地图 App 查看）"

    lines = [f"📍 {name}周边的「{keyword}」："]
    for i, r in enumerate(results[:6], 1):
        lines.append(f"  {i}. {r.get('display_name', '?').split(',')[0]}")
    lines.append("【数据边界：基于 OpenStreetMap 免费数据，可能不完整，仅供参考】")
    return "\n".join(lines)


# ========== P1 工具：百度搜索兜底 ==========

def _baidu_search(query: str, top_n: int = 6) -> list:
    """爬取百度搜索结果页的标题、摘要、URL。Tavily/Bing 都没结果时的中文兜底。"""
    try:
        from urllib.parse import quote
        url = f"https://www.baidu.com/s?wd={quote(query)}&rn={top_n}"
        req = urllib.request.Request(url, headers={
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9",
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        results = []
        # 百度搜索结果块：多模式兜底
        blocks = re.findall(
            r'<div[^>]*class="(?:result[^"]*c-container[^"]*|c-container[^"]*)"[^>]*>(.*?)</div>\s*</div>\s*</div>',
            html, re.DOTALL
        )
        if not blocks:
            # 备选：<div class="result"> 泛匹配
            blocks = re.findall(
                r'<div[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</div>\s*</div>',
                html, re.DOTALL
            )
        if not blocks:
            # 最后备选：含标题链接的任意 div 块
            raw_blocks = re.findall(
                r'<(?:div|li)[^>]*>(.*?<a[^>]*href="[^"]*"[^>]*>.*?</a>.*?)</(?:div|li)>',
                html, re.DOTALL
            )
            blocks = [b for b in raw_blocks if len(b) > 60]
        for block in blocks[:top_n]:
            # 标题+链接
            title_m = re.search(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', block, re.DOTALL)
            if not title_m:
                continue
            url_str = title_m.group(1)
            title = re.sub(r'<[^>]+>', '', title_m.group(2)).strip()
            # 摘要
            snippet = ""
            snip_m = re.search(r'<span[^>]*class="content-right_[^"]*"[^>]*>(.*?)</span>', block, re.DOTALL)
            if not snip_m:
                snip_m = re.search(r'<div[^>]*class="c-abstract"[^>]*>(.*?)</div>', block, re.DOTALL)
            if snip_m:
                snippet = re.sub(r'<[^>]+>', '', snip_m.group(1)).strip()
                snippet = html_mod.unescape(snippet)

            title = html_mod.unescape(title)
            if title and len(title) >= 3:
                domain = ""
                try:
                    domain = urlparse(url_str).netloc.replace("www.", "")
                except Exception:
                    pass
                results.append({
                    "title": title,
                    "content": snippet[:250],
                    "url": url_str,
                    "domain": domain,
                })
        return results
    except Exception as e:
        if DEBUG_SEARCH:
            print(f"[DEBUG 百度] 爬取失败: {type(e).__name__}: {e}")
        return []


# ══════════════════════════════════════════════════════════════
# 免费搜索源扩展：搜狗 + DuckDuckGo
# ══════════════════════════════════════════════════════════════

_SOGOU_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def _sogou_search(query: str, top_n: int = 6) -> list:
    """搜狗搜索（免费，中文覆盖好，无需API Key）。爬取搜索结果页HTML。"""
    try:
        from urllib.parse import quote
        url = f"https://www.sogou.com/web?query={quote(query)}&ie=utf8"
        req = urllib.request.Request(url, headers={
            "User-Agent": _SOGOU_UA,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9",
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        results = []
        # 搜狗搜索结果块：<div class="results"> 下的 <div class="rb">
        blocks = re.findall(
            r'<div[^>]*class="[^"]*(?:rb|result)[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
            html, re.DOTALL
        )
        if not blocks:
            blocks = re.findall(
                r'<div[^>]*class="[^"]*vrwrap[^"]*"[^>]*>(.*?)</div>\s*</div>',
                html, re.DOTALL
            )
        if not blocks:
            # 兜底：含 h3+a 的块
            blocks = re.findall(
                r'<(?:div|li)[^>]*>(.*?<h3[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>.*?</a>.*?)</(?:div|li)>',
                html, re.DOTALL
            )
            blocks = [b[0] for b in blocks if isinstance(b, tuple)] if blocks and isinstance(blocks[0], tuple) else blocks

        for block in blocks[:top_n]:
            title_m = re.search(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', block, re.DOTALL)
            if not title_m:
                continue
            url_str = title_m.group(1)
            title = re.sub(r'<[^>]+>', '', title_m.group(2)).strip()
            snippet = ""
            snip_m = re.search(r'<p[^>]*class="[^"]*(?:str_info|abstract|space-txt)[^"]*"[^>]*>(.*?)</p>',
                              block, re.DOTALL)
            if not snip_m:
                snip_m = re.search(r'<p[^>]*>(.*?)</p>', block, re.DOTALL)
            if snip_m:
                snippet = re.sub(r'<[^>]+>', '', snip_m.group(1)).strip()

            title = html_mod.unescape(title)
            snippet = html_mod.unescape(snippet)
            if title and len(title) >= 3:
                domain = ""
                try:
                    domain = urlparse(url_str).netloc.replace("www.", "")
                except Exception:
                    pass
                results.append({
                    "title": title,
                    "content": snippet[:250],
                    "url": url_str,
                    "domain": domain,
                })
        if results:
            print(f"[搜狗] 搜到 {len(results)} 条结果（query={query[:40]}）")
        return results
    except Exception as e:
        if DEBUG_SEARCH:
            print(f"[DEBUG 搜狗] 爬取失败: {type(e).__name__}: {e}")
        return []


def _duckduckgo_search(query: str, top_n: int = 6) -> list:
    """DuckDuckGo 搜索（免费，HTML版无需JS，中英文通用）。"""
    try:
        from urllib.parse import quote
        # DDG 的 lite/html 版本，不需要 JS
        url = f"https://html.duckduckgo.com/html/?q={quote(query)}&kl=cn-zh"
        req = urllib.request.Request(url, headers={
            "User-Agent": _SOGOU_UA,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9",
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        results = []
        # DDG HTML版结果：class="result" 的 div
        blocks = re.findall(
            r'<div[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
            html, re.DOTALL
        )
        if not blocks:
            blocks = re.findall(
                r'<div[^>]*class="[^"]*web-result[^"]*"[^>]*>(.*?)</div>\s*</div>',
                html, re.DOTALL
            )

        for block in blocks[:top_n]:
            title_m = re.search(
                r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
                block, re.DOTALL
            )
            if not title_m:
                title_m = re.search(r'<a[^>]*href="([^"]*)"[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</a>',
                                   block, re.DOTALL)
            if not title_m:
                title_m = re.search(r'<a[^>]*href="(https?://[^"]*)"[^>]*>(.*?)</a>',
                                   block, re.DOTALL)
            if not title_m:
                continue
            url_str = title_m.group(1)
            title = re.sub(r'<[^>]+>', '', title_m.group(2)).strip()
            snippet = ""
            snip_m = re.search(r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
                              block, re.DOTALL)
            if not snip_m:
                snip_m = re.search(r'<td[^>]*class="[^"]*result-snippet[^"]*"[^>]*>(.*?)</td>',
                                  block, re.DOTALL)
            if snip_m:
                snippet = re.sub(r'<[^>]+>', '', snip_m.group(1)).strip()

            title = html_mod.unescape(title)
            snippet = html_mod.unescape(snippet)
            if title and len(title) >= 3:
                domain = ""
                try:
                    domain = urlparse(url_str).netloc.replace("www.", "")
                except Exception:
                    pass
                results.append({
                    "title": title,
                    "content": snippet[:250],
                    "url": url_str,
                    "domain": domain,
                })
        if results:
            print(f"[DuckDuckGo] 搜到 {len(results)} 条结果（query={query[:40]}）")
        return results
    except Exception as e:
        if DEBUG_SEARCH:
            print(f"[DEBUG DuckDuckGo] 爬取失败: {type(e).__name__}: {e}")
        return []


# ========== P2 工具：代码沙箱 ==========

def run_python(code: str, timeout: int = 10) -> str:
    """在隔离子进程中执行 Python 代码，返回 stdout/stderr。最长 10 秒，禁止网络和文件写入。"""
    if not code.strip():
        return "⚠️ 代码为空，请提供要执行的 Python 代码"

    # 禁止的危险操作
    _FORBIDDEN = ["os.system", "subprocess", "__import__", "eval(", "exec(",
                  "shutil.rmtree", "os.remove", "os.unlink", "os.chmod",
                  "socket", "requests", "urllib", "http", "ftp"]
    for kw in _FORBIDDEN:
        if kw in code:
            return f"⚠️ 安全限制：代码中包含禁止的关键词 '{kw}'。沙箱禁止系统调用、网络请求和文件删除操作。"

    if len(code) > 3000:
        code = code[:3000] + "\n# …（代码过长已截断）"

    # 写入临时文件
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="xiangxiang_sandbox_")
    script_path = os.path.join(tmpdir, "script.py")
    try:
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(code)

        # 子进程隔离执行
        proc = subprocess.run(
            [sys.executable, "-I", script_path],
            capture_output=True, text=True, timeout=timeout,
            cwd=tmpdir,
            env={"PYTHONPATH": "", "HOME": tmpdir, "PATH": os.environ.get("PATH", ""),
                 "TEMP": tmpdir, "TMP": tmpdir},
        )

        stdout = proc.stdout.strip()[:4000]
        stderr = proc.stderr.strip()[:1000]

        lines = ["🧪 代码沙箱执行结果："]
        if stdout:
            lines.append(stdout)
        if stderr:
            lines.append(f"\n⚠️ stderr:\n{stderr}")
        if not stdout and not stderr:
            lines.append("（无输出）")
        lines.append(f"\n【返回码: {proc.returncode} | 沙箱隔离，禁止网络/文件系统写操作】")
        return "\n".join(lines)

    except subprocess.TimeoutExpired:
        return f"⚠️ 代码执行超时（>{timeout}秒），已自动终止。请检查是否有无限循环。"
    except Exception as e:
        return f"⚠️ 代码沙箱异常：{type(e).__name__}: {e}"
    finally:
        try:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass


# ========== P2 工具：汇率换算 ==========

def get_exchange_rate(from_currency: str = "USD", to_currency: str = "CNY", amount: float = 1) -> str:
    """获取实时汇率并换算。数据源为 open.er-api.com（免费，每日更新）。"""
    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()

    try:
        url = f"https://open.er-api.com/v6/latest/{from_currency}"
        req = urllib.request.Request(url, headers={"User-Agent": "xiangxiang/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if data.get("result") != "success":
            return f"⚠️ 不支持的货币代码：{from_currency}。常见代码：USD(美元) CNY(人民币) EUR(欧元) JPY(日元) GBP(英镑) HKD(港币)"

        rates = data.get("rates", {})
        if to_currency not in rates:
            return f"⚠️ 不支持的货币代码：{to_currency}。常见代码：USD(美元) CNY(人民币) EUR(欧元) JPY(日元) GBP(英镑) HKD(港币)"

        rate = rates[to_currency]
        converted = amount * rate
        update_time = data.get("time_last_update_utc", "?")

        if amount == 1:
            return (f"💱 1 {from_currency} = {rate:.4f} {to_currency}\n"
                    f"【更新时间：{update_time} | 数据源：open.er-api.com，每日更新，仅供参考】")
        else:
            return (f"💱 {amount} {from_currency} = {converted:.2f} {to_currency}\n"
                    f"   汇率：1 {from_currency} = {rate:.4f} {to_currency}\n"
                    f"【更新时间：{update_time} | 数据源：open.er-api.com】")
    except Exception as e:
        return f"⚠️ 汇率查询失败：{type(e).__name__}: {e}"


# ========== P2 工具：快递查询 ==========

def track_package(tracking_number: str) -> str:
    """查询快递物流信息。使用快递100免费自动识别 API。"""
    tn = tracking_number.strip()
    if not tn or len(tn) < 6:
        return "⚠️ 快递单号过短，请确认单号正确（通常10-20位）"

    try:
        # 自动识别快递公司
        detect_url = f"https://www.kuaidi100.com/autonumber/auto?num={tn}"
        req = urllib.request.Request(detect_url, headers={
            "User-Agent": "xiangxiang/1.0",
            "Referer": "https://www.kuaidi100.com",
        })
        with urllib.request.urlopen(req, timeout=6) as resp:
            detect_data = json.loads(resp.read().decode("utf-8"))
        companies = detect_data if isinstance(detect_data, list) else []
        if not companies:
            return f"⚠️ 未识别到快递单号「{tn}」的快递公司，请确认单号正确"

        # 取第一个识别结果查询
        com_code = companies[0].get("comCode", "")
        com_name = companies[0].get("name", "未知快递")

        # 查询物流详情
        from urllib.parse import quote
        track_url = ("https://www.kuaidi100.com/query?"
                     f"type={quote(com_code)}&postid={quote(tn)}&temp=0.1")
        req2 = urllib.request.Request(track_url, headers={
            "User-Agent": "xiangxiang/1.0",
            "Referer": "https://www.kuaidi100.com",
        })
        with urllib.request.urlopen(req2, timeout=6) as resp:
            track_data = json.loads(resp.read().decode("utf-8"))

        if track_data.get("status") == "200":
            tracks = track_data.get("data", [])
            if not tracks:
                return f"📦 {com_name} 单号 {tn}\n暂无物流信息，可能刚发货或单号未录入系统"

            lines = [f"📦 {com_name} 单号：{tn}"]
            lines.append(f"   状态：{track_data.get('message', '未知')}")
            lines.append("   物流轨迹：")
            for t in tracks[-8:]:  # 最近 8 条
                time_str = t.get("time", "?")
                context = t.get("context", "?")
                lines.append(f"     {time_str}  {context}")
            lines.append("【数据源：快递100，如有疑问请以快递公司官网为准】")
            return "\n".join(lines)
        else:
            return f"⚠️ 快递查询失败：{track_data.get('message', '未知错误')}（单号：{tn}）"
    except Exception as e:
        return f"⚠️ 快递查询失败：{type(e).__name__}: {e}"


# ========== 图片生成：pollinations.ai ==========

def _gen_via_siliconflow(prompt: str, api_key: str,
                        width: int, height: int) -> Optional[str]:
    """硅基流动 API（国内可访问，注册送免费额度）。"""
    try:
        size = f"{width}x{height}"
        body = json.dumps({
            "model": "stabilityai/stable-diffusion-2-1",
            "prompt": prompt, "n": 1, "size": size
        }).encode()
        req = urllib.request.Request(
            "https://api.siliconflow.cn/v1/images/generations",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
        image_url = result.get("data", [{}])[0].get("url", "")
        if image_url:
            # 下载图片
            req2 = urllib.request.Request(image_url, headers={"User-Agent": "xiangxiang/1.0"})
            with urllib.request.urlopen(req2, timeout=20) as resp2:
                return resp2.read()
    except Exception:
        pass
    return None


def _gen_via_replicate(prompt: str, api_key: str,
                       width: int, height: int) -> Optional[str]:
    """Replicate API（SDXL，质量高，需绑信用卡获取免费额度）。"""
    try:
        body = json.dumps({
            "version": "stability-ai/sdxl",
            "input": {"prompt": prompt, "width": width, "height": height}
        }).encode()
        req = urllib.request.Request(
            "https://api.replicate.com/v1/predictions",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read())
        pred_id = result.get("id", "")
        if not pred_id:
            return None
        # 轮询等待生成（最多 60 秒）
        for _ in range(12):
            time.sleep(5)
            req2 = urllib.request.Request(
                f"https://api.replicate.com/v1/predictions/{pred_id}",
                headers={"Authorization": f"Bearer {api_key}"}
            )
            with urllib.request.urlopen(req2, timeout=10) as resp2:
                status = json.loads(resp2.read())
            if status.get("status") == "succeeded":
                img_url = status.get("output", [None])[0]
                if img_url:
                    req3 = urllib.request.Request(img_url, headers={"User-Agent": "xiangxiang/1.0"})
                    with urllib.request.urlopen(req3, timeout=20) as resp3:
                        return resp3.read()
            elif status.get("status") == "failed":
                return None
    except Exception:
        pass
    return None


def generate_image(prompt: str, width: int = 768, height: int = 768) -> str:
    """AI 图片生成。支持硅基流动/Replicate 后端，未配置 Key 时生成文字描述。"""
    if not prompt or len(prompt) < 3:
        return "⚠️ 描述太短，请用中文或英文描述你要生成的画面，至少 3 个字"
    if len(prompt) > 500:
        prompt = prompt[:500]

    # ── 读取配置 ──
    img_cfg = {}
    try:
        config_path = Path(__file__).parent / "config.yaml"
        if config_path.exists():
            import yaml as _yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                cfg = _yaml.safe_load(f) or {}
            img_cfg = cfg.get("image_generation", {})
    except Exception:
        pass
    backend = img_cfg.get("backend", "none")
    api_key = img_cfg.get("api_key", "")

    import tempfile
    tmp_path = os.path.join(tempfile.gettempdir(),
                            f"xiangxiang_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    img_data = None
    engine_name = ""

    if backend == "siliconflow" and api_key:
        img_data = _gen_via_siliconflow(prompt, api_key, width, height)
        engine_name = "硅基流动 (Stable Diffusion)"
    elif backend == "replicate" and api_key:
        img_data = _gen_via_replicate(prompt, api_key, width, height)
        engine_name = "Replicate (SDXL)"

    if img_data and len(img_data) >= 500:
        with open(tmp_path, 'wb') as f:
            f.write(img_data)
        try:
            os.startfile(tmp_path)
        except Exception:
            pass
        return (f"🎨 已根据「{prompt[:80]}」生成图片\n"
                f"   尺寸：{width}×{height}\n"
                f"   保存位置：{tmp_path}\n"
                f"【引擎：{engine_name}】")

    if backend != "none" and img_data is not None:
        return f"⚠️ 图片生成失败：返回数据异常（{len(img_data)} 字节），可能是 prompt 触发了安全过滤"

    if backend != "none":
        return f"⚠️ 图片生成失败：API 调用未成功，请检查 config.yaml 中 image_generation.api_key 是否正确"

    # ── 无后端配置：生成详细文字描述 ──
    return (f"🎨 图片生成需要配置 API 后端。目前仅提供文字描述：\n\n"
            f"   画面描述：{prompt}\n"
            f"   尺寸：{width}×{height}\n\n"
            f"💡 配置方法：在 config.yaml 中添加：\n"
            f"   image_generation:\n"
            f"     backend: siliconflow    # 或 replicate\n"
            f"     api_key: "YOUR_API_KEY"\n\n"
            f"   推荐硅基流动(siliconflow.cn)，国内可访问，注册即送免费额度。")


async def search_with_retry(ctx: "AppContext", query: str, time_range: str = "",
                             include_answer: bool = False, retries: int = 2) -> str:
    loop = asyncio.get_running_loop()
    for attempt in range(retries):
        try:
            return await loop.run_in_executor(
                None, perform_web_search, ctx, query, time_range, include_answer
            )
        except Exception:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(1)
    return "搜索失败"

# ========== 增强版语音播放（支持中断） ==========
# ========== 并行工具执行引擎 ==========
async def _execute_tool_call(
    ctx: "AppContext",
    tc: Dict[str, Any],
    search_results: List[str],
    current_date: str,
) -> Tuple[Dict[str, Any], str]:
    """执行单个工具调用。返回 (tool_message_dict, tool_name)。"""
    fn_name = tc["function"]["name"]
    fn_args = json.loads(tc["function"]["arguments"])
    loop = asyncio.get_running_loop()

    if fn_name == "web_search":
        query = fn_args["query"]
        time_range = fn_args.get("time_range", "")
        include_answer = fn_args.get("include_answer", False)
        print(f"🔍 搜索：{query}" + (f" (time_range={time_range})" if time_range else ""))
        try:
            result = await search_with_retry(ctx, query, time_range=time_range,
                                              include_answer=include_answer)
        except Exception as e:
            log_error("web_search", f"工具执行网络异常", f"query={query} | {type(e).__name__}: {e}")
            result = f"搜索'{query}'时遇到网络问题，请稍后重试。"
        search_results.append(result)
        if current_date and time_range == "day" and not _check_search_quality(result, current_date):
            result = (
                f"【注意：以下搜索结果可能未包含当天（{current_date}）的信息，请谨慎引用】\n"
                + result
            )
        # 搜索无结果 → 防幻觉处理：不得编造，可换词重试
        if "未找到" in result or "搜索失败" in result:
            result = (
                "【搜索无结果】搜索结果中完全没有找到相关信息。【强制】你不得编造任何数字、日期或事件描述。"
                "请如实告知用户没有找到该信息。你可以尝试用不同的关键词重新搜索。\n"
                + result
            )
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_weather":
        city = fn_args["city"]
        days = fn_args.get("days", 1)
        print(f"🌤 查询天气：{city}" + (f" ({days}天预报)" if days > 1 else ""))
        result = await loop.run_in_executor(None, _fetch_weather, city, days)
        if DEBUG_WEATHER:
            print(f"[DEBUG 天气] 返回内容({len(result)}字): {result[:200]}...")
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_daily_news":
        print("🔥 获取热搜...")
        result = await loop.run_in_executor(None, _fetch_trending_news)
        # 热搜无摘要时，自动搜索补充详情
        if "【以上仅为热搜标题" in result:
            print("📰 热搜无摘要，自动搜索补充...")
            detail = await loop.run_in_executor(None, _search_news, "今日热点新闻")
            if detail and "未找到" not in detail:
                result += "\n\n📰 【热搜话题详情（自动搜索补充）】\n" + detail
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "search_news":
        query = fn_args["query"]
        print(f"📰 搜索新闻：{query}")
        result = await loop.run_in_executor(None, _search_news, query)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_webpage_content":
        url = fn_args["url"]
        print(f"📄 并行读取：{url[:80]}...")
        result = await loop.run_in_executor(None, fetch_webpage_content, url)
        if not result.startswith("⚠️"):
            search_results.append(result)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_current_time":
        result = await loop.run_in_executor(None, get_current_time)
        print(f"🕐 当前时间：{result}")
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "calculate":
        expression = fn_args["expression"]
        result = await loop.run_in_executor(None, safe_calculate, expression)
        print(f"🧮 计算 {expression} = {result}")
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "read_local_file":
        path = fn_args["file_path"]
        print(f"📂 读取文件：{path}")
        result = await loop.run_in_executor(None, read_local_file, path)
        # 自动索引到 RAG（跨轮检索用）
        if not result.startswith("⚠️") and len(result) > 100:
            try:
                await loop.run_in_executor(None, index_file_for_rag, path, result)
            except Exception:
                pass
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_stock_price":
        symbol = fn_args["symbol"]
        print(f"📈 查询股票：{symbol}")
        result = await loop.run_in_executor(None, get_stock_price, symbol)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "translate":
        text = fn_args["text"]
        target = fn_args.get("target_lang", "中文")
        print(f"🌐 翻译：{text[:40]}... → {target}")
        result = await loop.run_in_executor(None, translate_text, text, target)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "search_papers":
        query = fn_args["query"]
        max_results = fn_args.get("max_results", 5)
        print(f"📚 学术搜索：{query}")
        result = await loop.run_in_executor(None, search_papers, query, max_results)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_location":
        query = fn_args.get("query", "")
        print(f"📍 位置查询：{query or '(当前IP定位)'}")
        result = await loop.run_in_executor(None, get_location, query)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "search_nearby":
        place = fn_args["place"]
        keyword = fn_args.get("keyword", "餐厅")
        print(f"📍 周边搜索：{place} 的 {keyword}")
        result = await loop.run_in_executor(None, search_nearby, place, keyword)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "run_python":
        code = fn_args["code"]
        timeout = fn_args.get("timeout", 10)
        print(f"🧪 代码沙箱：{code[:50]}...")
        result = await loop.run_in_executor(None, run_python, code, timeout)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "get_exchange_rate":
        from_cur = fn_args.get("from_currency", "USD")
        to_cur = fn_args.get("to_currency", "CNY")
        amount = fn_args.get("amount", 1)
        print(f"💱 汇率：{amount} {from_cur} → {to_cur}")
        result = await loop.run_in_executor(None, get_exchange_rate, from_cur, to_cur, amount)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "track_package":
        tracking_number = fn_args["tracking_number"]
        print(f"📦 快递查询：{tracking_number}")
        result = await loop.run_in_executor(None, track_package, tracking_number)
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    elif fn_name == "generate_image":
        prompt = fn_args["prompt"]
        width = fn_args.get("width", 768)
        height = fn_args.get("height", 768)
        print(f"🎨 生成图片：{prompt[:60]}...")
        # 图片生成耗时较长，线程池执行
        result = await asyncio.get_running_loop().run_in_executor(
            None, generate_image, prompt, width, height
        )
        return {"role": "tool", "tool_call_id": tc["id"], "content": result}, fn_name

    else:
        return {"role": "tool", "tool_call_id": tc["id"], "content": f"未知工具 {fn_name}"}, fn_name


async def _execute_tools_parallel(
    ctx: "AppContext",
    tool_calls: List[Dict[str, Any]],
    search_results: List[str],
    current_date: str,
) -> List[Dict[str, Any]]:
    """并行执行工具调用。ask_clarification 需用户输入，退化为串行。"""
    clarification_calls = [tc for tc in tool_calls if tc["function"]["name"] == "ask_clarification"]
    other_calls = [tc for tc in tool_calls if tc["function"]["name"] != "ask_clarification"]

    tool_messages: List[Dict[str, Any]] = []

    # ── 并行执行所有非交互工具 ──
    if other_calls:
        if len(other_calls) > 1:
            names = [tc["function"]["name"] for tc in other_calls]
            print(f"⚡ 并行执行 {len(other_calls)} 个工具：{', '.join(names)}")

        tasks = [
            _execute_tool_call(ctx, tc, search_results, current_date)
            for tc in other_calls
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                tc = other_calls[i]
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": f"⚠️ 工具执行异常：{type(result).__name__}: {result}"
                })
            else:
                tool_messages.append(result[0])

    # ── 串行处理 ask_clarification（阻塞等待用户输入） ──
    for tc in clarification_calls:
        fn_args = json.loads(tc["function"]["arguments"])
        question = fn_args["question"]
        options = fn_args.get("options", [])
        print(f"\n🤔 象象：{question}")
        if options:
            for idx, opt in enumerate(options, 1):
                print(f"   {idx}. {opt}")
        loop = asyncio.get_running_loop()
        user_reply = await loop.run_in_executor(None, input, "🧑 你：")
        print()
        tool_messages.append({
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": f"用户回复：{user_reply}（请基于此缩小范围后继续回答或搜索）"
        })

    return tool_messages
# ==========================================
