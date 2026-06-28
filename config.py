"""xiangxiang config module"""
import sys, os, asyncio, json, re, time, dataclasses, warnings, yaml
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from openai import OpenAI, AsyncOpenAI
from tavily import TavilyClient

# 语音输入（可选依赖）
try:
    import sounddevice as sd
    _HAS_SOUNDDEVICE = True
except ImportError:
    _HAS_SOUNDDEVICE = False

try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=".*pkg_resources.*")
        import webrtcvad
    _HAS_WEBRTCVAD = True
except ImportError:
    _HAS_WEBRTCVAD = False

try:
    import vosk
    _HAS_VOSK = True
except ImportError:
    _HAS_VOSK = False

# ================= 配置加载 =================
def _load_config() -> dict:
    """加载 config.yaml，文件不存在时使用内置默认值。"""
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    return {}

_config = _load_config()
_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_CONFIG_MTIME = _CONFIG_PATH.stat().st_mtime if _CONFIG_PATH.exists() else 0


class ConfigWatcher:
    """配置热更新监视器：检测 config.yaml 变化时自动重载。"""

    def __init__(self):
        self._last_mtime = _CONFIG_MTIME
        self._change_count = 0

    def check(self) -> bool:
        """检查配置是否变化。返回 True 表示已重载。"""
        if not _CONFIG_PATH.exists():
            return False
        mtime = _CONFIG_PATH.stat().st_mtime
        if mtime > self._last_mtime:
            self._last_mtime = mtime
            self._change_count += 1
            try:
                with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
                    new_cfg = yaml.safe_load(f) or {}
                global _config
                _config = new_cfg
                # 更新可热的配置项
                global DEBUG_TTS, DEBUG_SEARCH, DEBUG_WEATHER
                dbg = new_cfg.get("debug", {})
                DEBUG_TTS = os.getenv("DEBUG_TTS", str(dbg.get("tts", False))).lower() in ("1", "true")
                DEBUG_SEARCH = os.getenv("DEBUG_SEARCH", str(dbg.get("search", False))).lower() in ("1", "true")
                DEBUG_WEATHER = os.getenv("DEBUG_WEATHER", str(dbg.get("weather", False))).lower() in ("1", "true")
                # 搜索/对话参数
                global SEARCH_CACHE_TTL, MAX_ITERATIONS, MAX_EMPTY_SEARCH_STREAK
                s = new_cfg.get("search", {})
                c = new_cfg.get("chat", {})
                SEARCH_CACHE_TTL = s.get("cache_ttl_seconds", 300)
                MAX_ITERATIONS = c.get("max_iterations", 5)
                MAX_EMPTY_SEARCH_STREAK = c.get("max_empty_search_streak", 2)
                print(f"🔄 配置已热更新（#{self._change_count}次）")
                return True
            except Exception as e:
                print(f"⚠️ 配置热更新失败：{e}，沿用旧配置")
        return False


config_watcher = ConfigWatcher()

# API 密钥（仅从环境变量读取，保证安全）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
QWEATHER_API_KEY = (
    os.getenv("QWEATHER_API_KEY", "")
    or _config.get("qweather", {}).get("api_key", "")
)  # 和风天气 API Key（环境变量优先，可在 config.yaml 的 qweather.api_key 中配置）
QWEATHER_API_HOST = (
    os.getenv("QWEATHER_API_HOST", "")
    or _config.get("qweather", {}).get("api_host", "")
)  # 和风天气专属域名，留空则使用旧共享域名（即将停用）

# LLM
DEEPSEEK_BASE_URL = _config.get("llm", {}).get("base_url", "https://api.deepseek.com")
MODEL_NAME = _config.get("llm", {}).get("model", "deepseek-chat")
MAX_TURNS = _config.get("llm", {}).get("max_turns", 3)

# TTS
VOICE_OPTIONS = _config.get("tts", {}).get("options", {
    "male": "zh-CN-YunyangNeural", "female": "zh-CN-XiaoxiaoNeural",
    "conan": "zh-CN-YunxiNeural",
})
DEFAULT_VOICE = _config.get("tts", {}).get("default_voice", "conan")

# 调试
DEBUG_TTS = os.getenv("DEBUG_TTS", str(_config.get("debug", {}).get("tts", False))).lower() in ("1", "true")
DEBUG_SEARCH = os.getenv("DEBUG_SEARCH", str(_config.get("debug", {}).get("search", False))).lower() in ("1", "true")
DEBUG_WEATHER = os.getenv("DEBUG_WEATHER", str(_config.get("debug", {}).get("weather", False))).lower() in ("1", "true")

# 语音输入
_vi = _config.get("voice_input", {})
AUDIO_SAMPLE_RATE = _vi.get("sample_rate", 16000)
AUDIO_CHUNK_MS = _vi.get("chunk_ms", 30)
VAD_AGGRESSIVENESS = _vi.get("vad_aggressiveness", 2)
VAD_SILENCE_TIMEOUT = _vi.get("silence_timeout", 1.0)
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH",
    str(Path(__file__).parent / _vi.get("vosk_model_path", "vosk-model-cn-0.22")))

# 记忆
_mem = _config.get("memory", {})
MEMORY_FILE = str(Path(__file__).parent / _mem.get("file", "xiangxiang_memory.json"))
LEARNING_LOG_FILE = str(Path(__file__).parent / _mem.get("learning_log", "xiangxiang_learning.jsonl"))
MAX_ASSISTANT_MEMORY_LENGTH = _mem.get("max_assistant_chars", 500)

# 反馈日志
FEEDBACK_LOG_FILE = str(Path(__file__).parent / "xiangxiang_feedback.jsonl")
_negative_keywords = [
    "不对", "不准", "瞎编", "编的", "错误", "不准确", "有问题",
    "不靠谱", "假的", "幻觉", "胡说", "乱说", "造假",
    "不对吧", "真的假的", "怎么可能", "搞错", "错了吧",
    "离谱", "不是这样", "你又", "又在", "还是不对",
    "差太多", "完全不对", "不是真的", "核实一下",
]

def record_user_feedback(user_input: str, last_answer: str, tool_results: Dict[str, str]):
    """检测用户负面反馈并记录到 JSONL，用于后续提示词迭代优化。"""
    if not any(kw in user_input for kw in _negative_keywords):
        return
    if not last_answer:
        return
    try:
        record = {
            "ts": datetime.now().isoformat(),
            "user_input": user_input[:200],
            "last_answer": last_answer[:500],
            "tool_results": {k: v[:300] for k, v in list(tool_results.items())[:5]},
            "feedback_tag": [kw for kw in _negative_keywords if kw in user_input],
        }
        with open(FEEDBACK_LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception:
        pass  # 反馈记录失败不影响主流程

# ── 统一错误日志 ──
_ERROR_LOG_PATH = str(Path(__file__).parent / "xiangxiang_errors.log")
def log_error(module: str, msg: str, detail: str = ""):
    """统一错误日志。关键路径（工具/API/TTS）的错误必须记录。"""
    ts = datetime.now().isoformat()
    line = f"[{ts}] [{module}] {msg}"
    if detail:
        line += f" | {detail[:500]}"
    try:
        with open(_ERROR_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except Exception:
        pass
    # DEBUG 模式下同时打印
    if DEBUG_SEARCH or DEBUG_TTS or DEBUG_WEATHER:
        print(f"[ERROR] {msg}")

# 搜索缓存 TTL
SEARCH_CACHE_TTL = _config.get("search", {}).get("cache_ttl_seconds", 300)

# ── 集中管理的魔法数字 ──
SEARCH_MAX_RESULTS = _config.get("search", {}).get("max_results", 8)
SEARCH_MAX_CHARS = _config.get("search", {}).get("max_chars", 400)
SEARCH_TOP_N = _config.get("search", {}).get("top_n", 5)
MAX_ITERATIONS = _config.get("chat", {}).get("max_iterations", 5)
MAX_EMPTY_SEARCH_STREAK = _config.get("chat", {}).get("max_empty_search_streak", 2)
TTS_SPEAK_TIMEOUT = _config.get("tts", {}).get("speak_timeout", 180)
TTS_CANCEL_WAIT = _config.get("tts", {}).get("cancel_wait", 5)
# ==============================================

if not DEEPSEEK_API_KEY:
    print("[ERROR] 环境变量 DEEPSEEK_API_KEY 未设置，程序退出。")
    sys.exit(1)
if not TAVILY_API_KEY:
    print("[ERROR] 环境变量 TAVILY_API_KEY 未设置，程序退出。")
    sys.exit(1)

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
async_client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# ================= 应用上下文（收敛全部全局可变状态）=================
@dataclasses.dataclass
class AppContext:
    """应用上下文：收敛所有全局可变状态，便于后续模块化拆分。"""
    # ── 语音播报控制 ──
    stop_playback: bool = False
    current_playback_proc: Optional[asyncio.subprocess.Process] = None

    # ── 搜索结果缓存（分层 TTL） ──
    search_cache: Dict[str, Tuple[str, float, float]] = dataclasses.field(default_factory=dict)
    search_cache_ttl: float = SEARCH_CACHE_TTL  # 默认 300s

    # 缓存 TTL 分层：新闻 120s，网页 600s，默认 300s
    _CACHE_TTL_MAP: Dict[str, float] = dataclasses.field(default_factory=lambda: {
        "news": 120.0, "热点": 120.0, "热搜": 120.0,
        "百科": 600.0, "定义": 600.0, "什么是": 600.0,
        "天气": 0, "时间": 0, "计算": 0,  # 不过期（这些走预取路径）
    })

    def _cache_ttl_for(self, query: str) -> float:
        for key, ttl in self._CACHE_TTL_MAP.items():
            if key in query:
                return ttl
        return self.search_cache_ttl

    # ── 音频输入（运行时注入） ──
    audio_processor: Optional["AudioInputProcessor"] = None
    voice_engine: Optional["VoiceInteractionEngine"] = None

    # ── 对话追踪（延迟初始化，避免循环依赖）──
    tracker: Any = None
    all_topics: set = dataclasses.field(default_factory=set)

    def get_cached_search(self, query: str) -> Optional[str]:
        """读取搜索缓存，按分层 TTL 淘汰。"""
        entry = self.search_cache.get(query)
        if entry is None:
            return None
        result, ts, entry_ttl = entry
        if time.time() - ts > entry_ttl:
            del self.search_cache[query]
            return None
        return result

    def set_cached_search(self, query: str, result: str):
        ttl = self._cache_ttl_for(query)
        self.search_cache[query] = (result, time.time(), ttl)

    # ── 防幻觉：事实模式追踪 ──
    current_mode: str = "free"  # free | advisory | strict
    tool_results: Dict[str, str] = dataclasses.field(default_factory=dict)  # 工具名 → 返回内容

    def check_config(self):
        """每轮对话前检查配置热更新。"""
        config_watcher.check()

tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "搜索实时信息。经典文学/常识可直接回答。天气、股价等实时数据务必搜索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，如'北京今天天气预报'"},
                    "time_range": {
                        "type": "string",
                        "enum": ["day", "week", "month", "year"],
                        "description": "时间范围。day=最近一天(突发新闻), week=最近一周, 不填=不限时间。天气/百科等不设限。"
                    },
                    "include_answer": {
                        "type": "boolean",
                        "description": "是否包含AI生成摘要。天气/股价等需要具体数据的查询建议设为true。默认false。"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ask_clarification",
            "description": "当用户问题过于宽泛时，向用户提问以缩小范围。例如'今天有什么大事'→先问哪方面。不要滥用，仅在确实需要时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "向用户提出的澄清问题"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选的建议选项（2-4个），帮助用户快速选择"
                    }
                },
                "required": ["question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_webpage_content",
            "description": "获取网页的完整文本内容。当搜索结果摘要信息不足、需要核实细节或深入了解某篇文章时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "网页URL，必须是 http/https 开头的完整链接"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前精确时间（含星期）。当用户问'现在几点''当前时间'时使用。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算。遇到复杂运算、大量数字或需要精确结果时使用，避免心算出错。支持四则运算、幂、开方、三角函数、对数等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 '(123+456)*0.8'、'sqrt(144)'、'sin(pi/4)'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气、逐小时预报和未来几天预报。包含温度/体感/湿度/风力/能见度/降水概率。天气类问题必须用此工具，不要用web_search搜天气。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如'北京'、'上海'、'tokyo'"},
                    "days": {"type": "integer", "description": "预报天数，1-30。1=仅今天，7=未来一周，30=未来一个月。默认1。"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_daily_news",
            "description": "获取当前百度热搜榜。用户问'今天有什么新闻''热搜有什么'时使用。返回 Top 10 热搜标题。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "搜索新闻。用户问特定领域新闻（如'科技新闻''体育新闻'）或特定事件时使用。比web_search更适合新闻类查询。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "新闻搜索关键词，如'科技'、'欧冠'、'AI最新动态'"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": "读取本地文件内容。支持 .txt .pdf .docx .md .py .json 等格式。用户说'帮我看看这个文件''读一下XX'时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "文件的完整路径，如 C:\\Users\\xxx\\document.pdf 或 /home/user/file.txt"}
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "查询股票实时行情。支持A股/港股/美股。输入股票代码(SH600519)或常见中文名(茅台/腾讯/苹果)。股价/股票/行情/涨跌类问题必用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码或名称。A股如SH600519(茅台)、SZ300750(宁德)；港股如HK00700(腾讯)；美股如AAPL(苹果)。也支持中文名：茅台、腾讯、苹果等。"}
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "translate",
            "description": "翻译文本。支持中英日韩法德俄西等多种语言互译。用户说'翻译''用XX语怎么说'时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "要翻译的文本"},
                    "target_lang": {"type": "string", "description": "目标语言，如'中文'、'英文'、'日语'、'韩语'、'法语'、'德语'。默认'中文'。"}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": "搜索学术论文。用户问'有没有XX相关的论文''查一下XX研究''XX领域最新论文'时使用。支持中英文查询，覆盖 Semantic Scholar + arXiv。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "论文搜索关键词，如'machine learning attention mechanism'、'量子计算 纠错'"},
                    "max_results": {"type": "integer", "description": "返回论文数，默认5，最大10"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_location",
            "description": "获取当前位置（IP定位，大约城市级）或查询指定地点的坐标信息。用户问'我在哪'、'XX在哪'时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询的地名，如'北京天安门'、'上海浦东'。不填则返回当前IP大概位置。"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_nearby",
            "description": "搜索指定地点周边的设施（餐厅、咖啡馆、银行、医院等）。用户问'XX附近有什么好吃的''XX周边哪里有银行'时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "参考地点，如'北京天安门'、'上海南京路'"},
                    "keyword": {"type": "string", "description": "搜索关键词，如'餐厅'、'咖啡'、'银行'、'医院'。默认'餐厅'。"}
                },
                "required": ["place"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "在安全沙箱里执行 Python 代码。用户说'帮我写个脚本''算一下X'且复杂度超过简单计算时使用。禁止网络/文件写。最长10秒。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "要执行的 Python 代码，如 'for i in range(10): print(i)'"},
                    "timeout": {"type": "integer", "description": "最大执行秒数，默认10秒"}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "查询实时汇率并进行换算。用户问'XX元等于多少美元''今天美元汇率''100欧元换多少人民币'时使用。支持全球 160+ 货币。",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {"type": "string", "description": "源货币代码，如 USD(美元)、CNY(人民币)、EUR(欧元)、JPY(日元)。默认 USD。"},
                    "to_currency": {"type": "string", "description": "目标货币代码。默认 CNY(人民币)。"},
                    "amount": {"type": "number", "description": "要换算的金额，默认1"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "track_package",
            "description": "查询快递物流信息。用户提供快递单号时使用。自动识别快递公司并返回物流轨迹。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tracking_number": {"type": "string", "description": "快递单号，如'SF1234567890'、'YT9876543210'"}
                },
                "required": ["tracking_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "用 AI 生成图片。需在 config.yaml 中配置 image_generation.backend 和 api_key（推荐硅基流动 siliconflow.cn，免费额度）。未配置时生成详细文字描述。",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "画面描述，如'一只戴着墨镜的柯基犬在海滩上冲浪'、'a cat wearing a wizard hat'"},
                    "width": {"type": "integer", "description": "图片宽度，默认768"},
                    "height": {"type": "integer", "description": "图片高度，默认768"}
                },
                "required": ["prompt"]
            }
        }
    },
]

# ========== 防幻觉：工具事实性分级 ==========
# ==========================================

def get_system_prompt(date_str: str, perception: dict = None) -> str:
    """Dynamic system prompt with compact tool table and minimal instructions."""
    base = (
        f"你是象象，AI助手。日期{date_str}。常识直接答，实时数据用工具。"
        "回答口语化，单emoji，无Markdown，不堆数字。"
        "对话历史中【历史摘要】开头的消息是旧对话压缩版，仅供参考话题上下文。"
        "工具路由：天气→get_weather 热搜→get_daily_news 新闻搜索→search_news "
        "通用搜索→web_search 股票→get_stock_price 翻译→translate "
        "汇率→get_exchange_rate 快递→track_package "
        "论文→search_papers 文件→read_local_file "
        "位置→get_location 周边→search_nearby 画图→generate_image "
        "计算→calculate 代码→run_python 读网页→get_webpage_content 时间→get_current_time。"
        "搜不到换词重试，多工具并行调用。历史信息可能过时，实时数据务必重新获取。"
    )

    if perception is None:
        perception = {}

    intent = perception.get("intent", "chat")
    sentiment = perception.get("sentiment", "neutral")
    needs_search = perception.get("needs_search", False)
    needs_clarification = perception.get("needs_clarification", False)
    is_followup = perception.get("is_followup", False)

    if needs_search:
        base += (
            "【搜索模式】直给答案别解释过程。多工具并行。"
            "新闻类：只用搜索结果原文，不添油加醋；没搜到就说没找到；注明来源。"
            "股票用get_stock_price，翻译用translate，不要用web_search替代。"
        )

    if needs_clarification:
        base += "【宽泛问题】先调用ask_clarification问清楚再行动，别瞎搜。"

    base += "【歧义】选最可能的解读直接答，别列菜单。"

    if is_followup:
        base += ("【追问】结合历史上下文深入展开。"
                 "天气/新闻/时间必须重新调工具，禁用历史数据。")

    if sentiment == 'urgent':
        base += "【急切】结论优先，细节后置。"
    elif sentiment == 'negative':
        base += "【负面】耐心温和，适度共情。"
    elif sentiment == 'positive':
        base += "【积极】可以活泼些。"
    elif sentiment == 'curious':
        base += "【好奇】可发散延伸。"

    if intent == 'command':
        base += "【命令】只确认执行，不搜索。"

    base += (
        "【底线】禁编造日期/数字/百分比/事件。无工具数据就别提时效性内容。"
        "不确定直说'我不确定'。无实时数据只聊常识。"
    )

    return base

def clean_markdown(text: str) -> str:
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[\s]*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[\s]*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = text.replace('```', '').replace('`', '')
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    return text.strip()

def sanitize_tts_text(text: str) -> str:
    # ── TTS 发音归一化：符号转可读文字 ──
    text = re.sub(r'℃|°\s*C', '度', text)                        # 17℃ / 17°C → 17度
    text = re.sub(r'(\d+)度\s*[~～\-—]\s*(\d+)度', r'\1到\2度', text)  # 17度~28度 → 17到28度
    text = re.sub(r'(\d+)\s*[~～]\s*(\d+)', r'\1到\2', text)     # 3~5 → 3到5
    text = re.sub(r'(\d+)%', r'百分之\1', text)                  # 50% → 百分之50
    text = re.sub(r'(\d+)\s*℉', r'\1华氏度', text)              # 华氏度

    text = ''.join(ch for ch in text if ch.isprintable() or ch in ('\n', ' ', '\t'))
    # ── 剥离来源标注等非内容噪音 ──
    text = re.sub(r'【[^】]*?】\s*\(来源[：:][^)]+\)', '', text)   # 【标题】(来源：xxx)
    text = re.sub(r'\(来源[：:][^)]+\)', '', text)                  # (来源：xxx)
    text = re.sub(r'（来源[：:][^）]+）', '', text)                  # （来源：xxx）
    text = re.sub(r'\[来源[：:][^\]]+\]', '', text)                 # [来源：xxx]
    text = re.sub(r'据\w{2,6}(报道|消息|了解|获悉|介绍)', '', text)  # 据XX报道/消息
    text = re.sub(r'——\w{2,8}(报道|消息)', '', text)                # ——XX报道
    text = re.sub(r'以上信息[^。！？.!?\n]{0,30}[。]?', '', text)    # 以上信息仅供参考等
    text = re.sub(r'（本文[^）]{0,40}）', '', text)                  # （本文来源...）
    # ── 格式清理 ──
    text = re.sub(r'\n\s*\n+', '。 ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[。，,、；;：:！!？?]{2,}', lambda m: m.group(0)[0], text)  # 连续标点去重
    text = re.sub(r'\s([，,、；;：:！!？?。])', r'\1', text)   # 标点前空格
    text = re.sub(r'([。！？.!?])\s+', r'\1', text)            # 句末标点后空格
    text = text.replace('•', ' ').replace('·', ' ')
    text = text.replace('*', '').replace('#', '')
    # ── emoji / 装饰符号清理 ──
    # 连续重复非中文字符 ≥3 次 → 压缩为1个（⭐⭐⭐⭐⭐ → ⭐）
    text = re.sub(r'([^一-鿿\w])\1{2,}', r'\1', text)
    # 纯装饰行（仅含分隔符和符号）→ 删除
    text = re.sub(r'^[\s\|\-\—\+＝=：:⭐🌟🔥💯✨🎉🎊👍👎❤💕💖💗💘💙💚💛💜🖤💝💞💟❣💔♥♦♣♠★☆☀☁☂☃☄☎☏☑☒☝☠☢☣☤☥☦☧☨☩☪☫☬☭☮☯☸☹☺☻☼☽☾☿♀♁♂♃♄♅♆♇♈♉♊♋♌♍♎♏♐♑♒♓]+$', '', text, flags=re.MULTILINE)
    # 剩余所有非 ASCII 的装饰符号（保留中文/英文/数字/标点）
    text = re.sub(r'[^一-鿿　-〿＀-￯a-zA-Z0-9\s\.\,\!\?\;\:\-\(\)\[\]\{\}《》""''°]', '', text)
    # 再次压缩可能因删除产生的连续标点/空格
    text = re.sub(r'[。，,、；;：:！!？?]{2,}', lambda m: m.group(0)[0], text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()

def _remove_date_prefix(content: str) -> str:
    m = re.match(r'^\[今天是[^\]]+\]\s*', content)
    if m:
        return content[m.end():]
    return content

# ══════════════════════════════════════════════════════════════
# 语义检索引擎：TF-IDF + 余弦相似度（零外部依赖，纯 Python）
# ══════════════════════════════════════════════════════════════

class _SemanticIndex:
    """轻量语义索引：字符 n-gram TF-IDF + 余弦相似度。
    用于记忆检索和 RAG 文件记忆。
    """

    def __init__(self):
        self._docs: Dict[str, str] = {}       # doc_id → text
        self._idf: Dict[str, float] = {}       # ngram → idf
        self._vectors: Dict[str, dict] = {}    # doc_id → {ngram: tfidf}

    @staticmethod
    def _tokenize(text: str) -> list:
        """字符 2-gram + 3-gram 分词。中文单字无意义，2-3字能捕捉语义。"""
        # 归一化：去标点、去空格
        clean = re.sub(r'[^一-鿿\w]', '', text)
        grams = []
        for n in (2, 3):
            for i in range(len(clean) - n + 1):
                grams.append(clean[i:i + n])
        return grams

    def index(self, doc_id: str, text: str):
        """索引或更新一篇文档。"""
        self._docs[doc_id] = text
        grams = self._tokenize(text)
        if not grams:
            return
        # TF
        tf = {}
        total = len(grams)
        for g in grams:
            tf[g] = tf.get(g, 0) + 1 / total
        self._vectors[doc_id] = tf
        # 更新全局 IDF
        n_docs = len(self._docs)
        for g in set(grams):
            df = sum(1 for v in self._vectors.values() if g in v)
            self._idf[g] = 1.0 + (n_docs + 1) / (df + 1)  # smooth IDF

    def remove(self, doc_id: str):
        """移除一篇文档。"""
        self._docs.pop(doc_id, None)
        self._vectors.pop(doc_id, None)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """语义搜索，返回 [(doc_id, score), ...]，按余弦相似度降序。"""
        q_grams = self._tokenize(query)
        if not q_grams or not self._vectors:
            return []
        # query TF-IDF
        q_vec = {}
        total = len(q_grams)
        for g in q_grams:
            q_vec[g] = q_vec.get(g, 0) + (self._idf.get(g, 1.0) / total)
        # 计算余弦相似度
        q_norm = (sum(v * v for v in q_vec.values())) ** 0.5
        if q_norm == 0:
            return []
        scored = []
        for doc_id, d_vec in self._vectors.items():
            dot = sum(q_vec.get(g, 0) * v for g, v in d_vec.items())
            d_norm = (sum(v * v for v in d_vec.values())) ** 0.5
            if d_norm > 0:
                scored.append((doc_id, dot / (q_norm * d_norm)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def to_dict(self) -> dict:
        """序列化为 JSON 可存储格式。"""
        return {"docs": self._docs, "idf": self._idf, "vectors": self._vectors}

    @classmethod
    def from_dict(cls, data: dict) -> "_SemanticIndex":
        """从 JSON 恢复。"""
        idx = cls()
        idx._docs = data.get("docs", {})
        idx._idf = data.get("idf", {})
        idx._vectors = data.get("vectors", {})
        return idx


# ── 全局索引实例 ──
_memory_index = _SemanticIndex()     # 对话记忆语义索引
_rag_index = _SemanticIndex()         # 已读文件内容索引
_RAG_INDEX_FILE = str(Path(__file__).parent / "xiangxiang_rag_index.json")


def _load_rag_index():
    """启动时加载 RAG 索引。"""
    global _rag_index
    try:
        if os.path.exists(_RAG_INDEX_FILE):
            with open(_RAG_INDEX_FILE, 'r', encoding='utf-8') as f:
                _rag_index = _SemanticIndex.from_dict(json.load(f))
    except Exception:
        pass


def _save_rag_index():
    """保存 RAG 索引到文件。"""
    try:
        with open(_RAG_INDEX_FILE, 'w', encoding='utf-8') as f:
            json.dump(_rag_index.to_dict(), f, ensure_ascii=False)
    except Exception:
        pass


def index_file_for_rag(file_path: str, content: str):
    """将文件内容索引到 RAG，支持跨轮检索。"""
    if not content or content.startswith("⚠️"):
        return
    # 分块（每 400 字一块，200 字重叠）
    chunks = []
    for i in range(0, len(content), 200):
        chunk = content[i:i + 400]
        if len(chunk) >= 20:
            chunks.append(chunk)
    # 索引每个块
    for j, chunk in enumerate(chunks):
        doc_id = f"{file_path}#chunk{j}"
        _rag_index.index(doc_id, chunk)
    # 索引完整内容（文件名检索用）
    _rag_index.index(file_path, Path(file_path).name + " " + content[:500])
    _save_rag_index()


def search_rag(query: str, top_k: int = 3) -> List[str]:
    """检索 RAG 索引中与查询最相关的文件片段。"""
    if not _rag_index._docs:
        return []
    results = _rag_index.search(query, top_k=top_k)
    snippets = []
    for doc_id, score in results:
        if score < 0.2:  # 相似度太低跳过
            continue
        text = _rag_index._docs.get(doc_id, "")
        if text:
            # 提取文件名
            file_name = doc_id.split("#chunk")[0]
            snippets.append(f"【{Path(file_name).name}】{text[:300]}")
    return snippets[:top_k]


def _extract_keywords(text: str) -> set:
    """从文本提取 2~3 字中文关键词，用于话题相关性计算。"""
    words = re.findall(r'[一-鿿]{2,3}', text)
    # 去停用词
    stop = {"可以", "还是", "应该", "如果", "什么", "怎么", "这个", "那个",
            "一个", "一下", "不是", "已经", "现在", "没有", "知道", "觉得",
            "可能", "或者", "因为", "所以", "但是", "不过", "然后", "就是"}
    return {w for w in words if w not in stop}


def _turn_tokens(msg: dict) -> int:
    """估算单条消息的 token 数（中文 ~1.5 字/token）。"""
    content = msg.get("content", "")
    return max(1, len(content) // 2)


def prune_messages(messages: List[Dict[str, Any]], max_turns: int = MAX_TURNS,
                   token_budget: int = 4000) -> List[Dict[str, Any]]:
    """智能裁剪：保留 system + 最多 token_budget 字的历史消息。
    - 工具消息一律丢弃（LLM 自行重搜）
    - 按话题相关性 + 时间衰减排序
    - 旧助手回复压缩为摘要（≤200字）
    - 最近一轮对话必定保留（保证追问衔接）
    """
    sys_msg = messages[0] if messages and messages[0]["role"] == "system" else None
    # 只取 user/assistant，丢弃 tool_calls
    turns = [
        m for m in (messages[1:] if sys_msg else messages)
        if m["role"] in ("user", "assistant") and "tool_calls" not in m
    ]
    if not turns:
        return [sys_msg] if sys_msg else []

    max_items = max_turns * 2

    # ── 当前查询（最后一轮 user 输入）──
    current_query = ""
    last_user_idx = -1
    for i, m in enumerate(reversed(turns)):
        if m["role"] == "user":
            current_query = m.get("content", "")
            last_user_idx = len(turns) - 1 - i
            break

    # ── 强制保留：最近一轮 user+assistant 必定入选 ──
    mandatory = set()
    if last_user_idx >= 0:
        mandatory.add(last_user_idx)
        # 对应的 assistant 回复（如果有）
        if last_user_idx + 1 < len(turns) and turns[last_user_idx + 1]["role"] == "assistant":
            mandatory.add(last_user_idx + 1)
    # 再向前保留一轮（上上次 assistant），防止追问时丢失"上文"
    if last_user_idx >= 2:
        mandatory.add(last_user_idx - 2)
        mandatory.add(last_user_idx - 1)

    # ── 语义相关性评分 ──
    scored = []
    if current_query and _memory_index._docs:
        semantic_results = _memory_index.search(current_query, top_k=len(turns))
        semantic_scores = {doc_id: score for doc_id, score in semantic_results}
    else:
        semantic_scores = {}

    for i, m in enumerate(turns):
        if i in mandatory:
            continue  # 强制保留的不参与竞争
        pos_weight = (i + 1) / len(turns)  # 位置权重：越新越高
        turn_id = f"turn{i // 2}" if m["role"] == "user" else f"turn{(i - 1) // 2}"
        semantic_score = semantic_scores.get(turn_id, 0.5) if current_query else 0.5
        score = pos_weight * 0.4 + semantic_score * 0.6
        scored.append((score, i, m))

    scored.sort(key=lambda x: x[0], reverse=True)

    # ── 选中：强制保留 + top 相关 ──
    selected_indices = set(mandatory)
    tokens_used = sum(_turn_tokens(turns[i]) for i in mandatory)
    for _, idx, m in scored:
        if len(selected_indices) >= max_items or tokens_used >= token_budget:
            break
        est = _turn_tokens(m)
        if tokens_used + est > token_budget * 1.2 and selected_indices:
            break
        selected_indices.add(idx)
        tokens_used += est

    # 按原始顺序排列
    result = [sys_msg] if sys_msg else []
    for i, m in enumerate(turns):
        if i not in selected_indices:
            continue
        if m["role"] == "assistant" and i < len(turns) - 6:
            # 旧回复压缩（3轮之前的才压缩）
            content = m.get("content", "")
            if len(content) > 200:
                m = {**m, "content": content[:200] + "…（已精简）"}
        result.append(m)

    return result


def load_memory() -> List[Dict[str, Any]]:
    """加载历史对话，含自动摘要标记，保持话题连续性。"""
    chat_history = []
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                memory = json.load(f)
            if isinstance(memory, list) and len(memory) > 0:
                full_count = 0
                summary_count = 0
                for m in memory:
                    if m["role"] == "user":
                        clean_content = _remove_date_prefix(m["content"])
                        chat_history.append({"role": "user", "content": clean_content})
                    elif m["role"] == "assistant":
                        clean_content = m.get("content", "")
                        if clean_content.endswith("…(已截断)"):
                            clean_content = clean_content[:-len("…(已截断)")]
                        if "【历史摘要】" in clean_content:
                            summary_count += 1
                        else:
                            full_count += 1
                        chat_history.append({"role": "assistant", "content": clean_content})
                max_chat = MAX_TURNS * 2
                if len(chat_history) > max_chat:
                    chat_history = chat_history[-max_chat:]
                detail = f"{full_count}轮完整 + {summary_count}轮摘要" if summary_count else f"{len(chat_history)//2}轮完整"
                print(f"🧠 已加载 {detail}")
        except Exception as e:
            print(f"[WARN]️ 记忆文件损坏：{e}，将重新开始")
    return chat_history

def _summarize_turn(content: str, max_len: int = 80) -> str:
    """提取对话的核心关键词作为一句话摘要。零 token 开销。"""
    # 提取首句（到第一个句号/感叹号/问号）
    first = re.split(r'[。！？!?\n]', content)[0]
    if len(first) <= max_len:
        return first
    # 提取中文关键词
    kw = re.findall(r'[一-鿿a-zA-Z0-9]{2,4}', content)
    # 去停用词
    stop = {"可以","还是","应该","如果","什么","怎么","这个","那个",
            "一个","一下","不是","已经","现在","没有","知道","觉得",
            "可能","或者","因为","所以","但是","不过","然后","就是",
            "我们","他们","她们","自己","大家","这些","那些"}
    meaningful = [w for w in kw if w not in stop][:10]
    return "、".join(meaningful) if meaningful else first[:max_len]


def save_memory(messages: List[Dict[str, Any]]):
    """保存对话 + 更新语义索引。最近 2 轮完整，更早压缩为摘要。"""
    msgs_to_save = []
    user_assistant_pairs = []
    for m in messages:
        if m["role"] == "user":
            clean_content = _remove_date_prefix(m["content"])
            user_assistant_pairs.append({"role": "user", "content": clean_content})
        elif m["role"] == "assistant" and "tool_calls" not in m:
            content = m.get("content", "")
            if user_assistant_pairs:
                user_assistant_pairs[-1]["assistant"] = content

    # 重建为扁平消息列表 + 语义索引
    total_pairs = len(user_assistant_pairs)
    for i, pair in enumerate(user_assistant_pairs):
        msgs_to_save.append({"role": "user", "content": pair["content"]})
        # 用户消息索引（用于后续语义检索）
        turn_id = f"turn{i}"
        _memory_index.index(turn_id, pair["content"])

        assistant_content = pair.get("assistant", "")
        if assistant_content:
            if total_pairs - i <= 3:
                if len(assistant_content) > MAX_ASSISTANT_MEMORY_LENGTH:
                    assistant_content = assistant_content[:MAX_ASSISTANT_MEMORY_LENGTH] + "…(已截断)"
                msgs_to_save.append({"role": "assistant", "content": assistant_content})
            else:
                summary = _summarize_turn(assistant_content)
                msgs_to_save.append({"role": "assistant",
                                     "content": f"【历史摘要】{summary}…(已精简)"})

    max_chat = MAX_TURNS * 2
    if len(msgs_to_save) > max_chat:
        msgs_to_save = msgs_to_save[-max_chat:]
    try:
        with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(msgs_to_save, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN]️ 保存记忆失败：{type(e).__name__}")

# ══════════════════════════════════════════════════════════════
# 错误日志统计
# ══════════════════════════════════════════════════════════════

def print_stats():
    """输出错误日志和反馈摘要。"""
    from collections import Counter
    print("\n📊 象象统计")
    print("=" * 40)

    # 错误日志
    err_path = Path(__file__).parent / "xiangxiang_errors.log"
    if err_path.exists():
        try:
            lines = err_path.read_text(encoding="utf-8").strip().split("\n")
            modules = Counter()
            err_types = Counter()
            for line in lines:
                if "] [" in line:
                    parts = line.split("] [")
                    if len(parts) >= 2:
                        modules[parts[1].split("]")[0]] += 1
                if "|" in line:
                    detail = line.split("|", 1)[-1].strip().split(":")[0]
                    err_types[detail] += 1
            print(f"📋 错误日志：{len(lines)} 条")
            if modules:
                print(f"   模块分布：{dict(modules.most_common(5))}")
            if err_types:
                print(f"   错误类型：{dict(err_types.most_common(5))}")
        except Exception:
            print("📋 错误日志：读取失败")
    else:
        print("📋 错误日志：暂无")

    # 反馈日志
    fb_path = Path(__file__).parent / "xiangxiang_feedback.jsonl"
    if fb_path.exists():
        try:
            fb_lines = fb_path.read_text(encoding="utf-8").strip().split("\n")
            fb_count = len(fb_lines)
            fb_tags = Counter()
            for line in fb_lines:
                try:
                    entry = json.loads(line)
                    for tag in entry.get("feedback_tag", []):
                        fb_tags[tag] += 1
                except Exception:
                    pass
            print(f"💬 用户反馈：{fb_count} 条")
            if fb_tags:
                print(f"   负面信号：{dict(fb_tags.most_common(5))}")
        except Exception:
            print("💬 用户反馈：读取失败")
    else:
        print("💬 用户反馈：暂无")

    # 学习日志
    learn_path = Path(__file__).parent / "xiangxiang_learning.jsonl"
    if learn_path.exists():
        try:
            learn_lines = learn_path.read_text(encoding="utf-8").strip().split("\n")
            total_turns = 0
            total_corrections = 0
            for line in learn_lines:
                try:
                    e = json.loads(line)
                    total_turns += e.get("turns", 0)
                    total_corrections += e.get("corrections", 0)
                except Exception:
                    pass
            rate = total_corrections / max(total_turns, 1) * 100
            print(f"📈 学习记录：{len(learn_lines)} 次会话，{total_turns} 轮对话")
            print(f"   纠正率：{rate:.1f}%（{total_corrections}/{total_turns}）")
        except Exception:
            pass
    print()


def _check_search_quality(search_results_text: str, current_date: str) -> bool:
    date_keywords = []
    match = re.search(r'(\d+)月(\d+)日', current_date)
    if match:
        month, day = match.groups()
        date_keywords.append(f"{month}月{day}日")
        date_keywords.append(f"{month}月{day}")
    if "今天" in search_results_text:
        return True
    for kw in date_keywords:
        if kw in search_results_text:
            return True
    return False


