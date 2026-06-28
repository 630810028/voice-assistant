"""xiangxiang main module"""
import sys, os, asyncio, json, re, time, threading, dataclasses, collections, argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Awaitable, Tuple

from config import (
    AppContext, client, async_client, MODEL_NAME, MAX_TURNS,
    DEFAULT_VOICE, VOICE_OPTIONS, DEBUG_TTS, DEBUG_SEARCH, DEBUG_WEATHER,
    MAX_ITERATIONS, MAX_EMPTY_SEARCH_STREAK,
    get_system_prompt, clean_markdown, sanitize_tts_text,
    prune_messages, load_memory, save_memory,
    record_user_feedback, VOSK_MODEL_PATH, print_stats,
    _load_rag_index, search_rag,
)
from tools import (
    _execute_tools_parallel, fetch_webpage_content, perform_web_search,
    search_with_retry,
)
from tts import (
    VoiceState, AudioInputProcessor, VoiceInteractionEngine,
    _warm_up_tts, speak, _make_keyboard_listener,
)
from checks import (
    _compute_mode, _extract_number_whitelist,
    _stream_response, _retry_api, self_check_answer, self_check_answer_strict,
    validate_numeric_facts, perceive, detect_user_feedback,
)
from checks import _MODE_PROMPTS, _MODE_TEMPERATURE
from router import route_intent, _fast_answer, _extract_city, _extract_days

# ========== 反思追踪器 ==========
# 用户隐性不满信号检测模式
_CORRECTION_PATTERNS = [
    (re.compile(r'^(不对|不是|错了|搞错|错误|你错)'), "direct_negation"),
    (re.compile(r'(再查|重新搜|再搜一下|再找找|搜一下)'), "re_search"),
    (re.compile(r'(你没理解|不是这个意思|我说的不是|没听懂|理解错)'), "misunderstanding"),
    (re.compile(r'(太少了|不够详细|还有吗|继续说|多说点|展开)'), "insufficient_detail"),
]


def detect_user_feedback(user_input: str) -> Optional[str]:
    """检测用户输入中是否包含对上一轮回答的不满信号。"""
    for pattern, sig_type in _CORRECTION_PATTERNS:
        if pattern.search(user_input):
            return sig_type
    return None


class ReflectionTracker:
    """反思追踪器：记录每轮交互质量，自适应调整后续策略。"""

    def __init__(self):
        self.total_turns = 0
        self.corrections = 0           # 被用户纠正次数
        self.search_attempts = 0        # 搜索尝试次数
        self.search_failures = 0        # 搜索失败/不足次数
        self.topic_streak = 0           # 同一话题连续轮数
        self.last_topic_keywords: set = set()
        self.current_strategy = "default"       # default / deep_search
        self.last_answer_quality = "normal"     # normal / corrected / insufficient

    def check_feedback(self, user_input: str) -> Optional[str]:
        """检查用户输入是否包含对上一轮回答的不满。返回信号类型。"""
        signal = detect_user_feedback(user_input)
        if signal:
            self.corrections += 1
            self.last_answer_quality = (
                "insufficient" if signal == "insufficient_detail" else "corrected"
            )
            return signal
        self.last_answer_quality = "normal"
        return None

    def update_topic(self, keywords: list):
        """更新话题追踪并检测追问螺旋。"""
        current = set(keywords)
        overlap = current & self.last_topic_keywords if self.last_topic_keywords else set()

        if overlap:
            self.topic_streak += 1
        else:
            self.topic_streak = 1

        self.last_topic_keywords = current

        # 螺旋检测：同一话题连续 ≥3 轮 → 升级搜索策略
        if self.topic_streak >= 3:
            self.current_strategy = "deep_search"
        elif self.topic_streak >= 2 and self.last_answer_quality != "normal":
            self.current_strategy = "deep_search"
        else:
            self.current_strategy = "default"

        return self.current_strategy

    def mark_search_result(self, success: bool):
        """记录搜索尝试结果。"""
        self.search_attempts += 1
        if not success:
            self.search_failures += 1

    def end_turn(self):
        """结束本轮对话。"""
        self.total_turns += 1

    def get_strategy_hint(self) -> str:
        """根据反思状态返回策略提示文本，注入到系统提示中。"""
        hints = []
        if self.current_strategy == "deep_search":
            hints.append(
                "【反思调整】该话题已持续多轮或上次回答不够充分，"
                "本次请进行深度搜索：尝试不同关键词组合，主动点开最有价值的原文阅读，"
                "给出比上一轮更全面、更深入的答案。"
            )
        if self.last_answer_quality == "corrected":
            hints.append(
                "【反思调整】上一轮回答被用户纠正，本次请更谨慎："
                "重新确认事实，加大搜索力度，不确定的内容要明确标注。"
            )
        return "\n".join(hints) if hints else ""

    def summary(self) -> str:
        """输出会话统计摘要。"""
        parts = [f"共 {self.total_turns} 轮对话"]
        if self.corrections:
            parts.append(f"用户纠正 {self.corrections} 次")
        if self.search_attempts:
            fail_rate = self.search_failures / max(self.search_attempts, 1)
            parts.append(f"搜索 {self.search_attempts} 次（成功率 {1 - fail_rate:.0%}）")
        return "，".join(parts)

    def save_learning_log(self):
        """追加学习日志到文件（JSONL 格式）。"""
        if self.total_turns == 0:
            return
        entry = {
            "date": datetime.now().isoformat(),
            "turns": self.total_turns,
            "corrections": self.corrections,
            "search_attempts": self.search_attempts,
            "search_failures": self.search_failures,
            "correction_rate": round(self.corrections / max(self.total_turns, 1), 3),
        }
        try:
            with open(LEARNING_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        except Exception:
            pass  # 日志写入失败不影响主流程
# ==================================
async def chat_with_tools(
    ctx: "AppContext",
    messages: List[Dict[str, Any]],
    max_iterations: int = 5,
    current_date: str = "",
    on_sentence: Optional[SentenceCallback] = None,
) -> Optional[str]:
    total_prompt_tokens = 0
    total_completion_tokens = 0
    has_streamed = on_sentence is not None
    search_results: list[str] = []
    ctx.tool_results = {}
    ctx.current_mode = "free"  # 每轮重置：首轮 LLM 决策用自由模式，工具执行后才提升
    _any_tool_called = False  # 本轮是否调用过任何工具
    _empty_search_streak = 0  # 连续空搜索计数
    # 强制工具关键词：命中则 LLM 不能直接凭训练数据回答
    _FORCE_TOOL_PATTERNS = [
        "天气", "气温", "下雨", "刮风", "湿度", "温度", "预报", "weather",
        "几度", "多少度", "什么天",
        "计算", "算一下", "等于", "多少加", "多少减", "多少乘", "多少除",
        "几点", "几号", "星期几", "今天日期", "现在时间", "当前时间",
    ]
    _user_question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            _user_question = m.get("content", "")
            break

    async def _finalize_answer(content: str) -> str:
        """回答自检：LLM 自检（strict 强制，advisory 按需）。
        正则校验由主循环统一处理，此处不重复。"""
        if not content:
            return content
        if ctx.current_mode == "strict":
            return await self_check_answer_strict(
                question=_user_question,
                answer=content,
                tool_results=ctx.tool_results,
                current_date=current_date,
            )
        if ctx.current_mode == "advisory" and search_results:
            return await self_check_answer(
                question=_user_question,
                answer=content,
                search_results=search_results,
                current_date=current_date,
            )
        return content

    def _print_usage(sub_prompt: int = 0, sub_completion: int = 0, final: bool = False):
        nonlocal total_prompt_tokens, total_completion_tokens
        total_prompt_tokens += sub_prompt
        total_completion_tokens += sub_completion
        if sub_prompt:
            print(f"📊 API 调用 — 输入: {sub_prompt}, 输出: {sub_completion}")
        if final:
            print(f"📊 [累计Token] 输入: {total_prompt_tokens}, 输出: {total_completion_tokens}, "
                  f"合计: {total_prompt_tokens + total_completion_tokens}")

    for i in range(max_iterations):
        try:
            # 流式模式 —— 并行处理内容输出和工具调用检测
            if has_streamed:
                tc_choice = "none" if (i == max_iterations - 1 and messages and messages[-1].get("role") == "tool") else None
                content, tool_calls, p, c = await _stream_response(
                    messages, on_sentence=on_sentence, tool_choice=tc_choice,
                    temperature=_MODE_TEMPERATURE.get(ctx.current_mode),
                )
                _print_usage(p, c)
                if not tool_calls:
                    # 无工具调用 → 检查是否漏掉了必需的工具
                    if (not _any_tool_called and i < max_iterations - 1 and
                        any(kw in _user_question for kw in _FORCE_TOOL_PATTERNS)):
                        messages.append({
                            "role": "user",
                            "content": "【系统指令】你的上一个回答没有使用任何工具获取实时数据。"
                            "你绝对不能凭训练数据回答天气/时间/计算类问题。"
                            "请立即调用合适的工具重新查询，这是强制要求。"
                        })
                        continue
                    _print_usage(final=True)
                    return await _finalize_answer(content or "")

                # 有工具调用 → 构造 assistant 消息 + 执行工具
                assistant_msg: Dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
                if content:
                    assistant_msg["content"] = content
                messages.append(assistant_msg)

                tool_messages = await _execute_tools_parallel(ctx, tool_calls, search_results, current_date)
                messages.extend(tool_messages)
                _any_tool_called = True

                # ── 模式切换 + 提示注入 ──
                called_names = [tc["function"]["name"] for tc in tool_calls]
                new_mode = _compute_mode(called_names)
                if new_mode != ctx.current_mode and new_mode != "free":
                    mode_label = {"strict": "🔍 严格事实模式", "advisory": "📋 半事实模式"}[new_mode]
                    print(f"\n{mode_label}")
                ctx.current_mode = new_mode
                for tm in tool_messages:
                    ctx.tool_results[tm.get("tool_call_id", "")] = tm.get("content", "")
                mode_prompt = _MODE_PROMPTS.get(ctx.current_mode, "")
                if ctx.current_mode in ("strict", "advisory"):
                    whitelist = _extract_number_whitelist(ctx.tool_results)
                    mode_prompt += whitelist
                if mode_prompt and messages and messages[-1]["role"] == "tool":
                    messages[-1]["content"] = messages[-1].get("content", "") + mode_prompt

                # 连续空搜索检测：2 次无结果 → 强制终止迭代
                _new_empty = sum(1 for tm in tool_messages
                                 if "未找到" in tm.get("content", "") or "搜索失败" in tm.get("content", ""))
                if _new_empty > 0:
                    _empty_search_streak += 1
                else:
                    _empty_search_streak = 0
                if _empty_search_streak >= 2:
                    messages.append({"role": "user", "content": "【系统指令】已连续多次搜索无结果。你绝对不能编造任何数字或事实。如果搜索结果中没有任何相关信息，请如实告诉用户没有找到相关数据，不要自作主张补充内容。立即给出最终回答，不要再调用任何工具。"})
                    content, _, p, c = await _stream_response(messages, on_sentence=on_sentence, tool_choice="none",
                        temperature=_MODE_TEMPERATURE.get(ctx.current_mode))
                    _print_usage(p, c, final=True)
                    return await _finalize_answer(content or "")

                continue  # 循环下一轮

        except Exception as e:
            print(f"❌ 工具调用失败：{type(e).__name__} - {e}")
            break

    # 搜索次数耗尽，强制生成最终回答
    if messages and messages[-1]["role"] == "tool":
        print("ℹ️ 搜索次数已达上限，象象正在基于已有信息整理回答...")
        try:
            content, _, p, c = await _stream_response(messages, on_sentence=on_sentence, tool_choice="none",
                temperature=_MODE_TEMPERATURE.get(ctx.current_mode))
            _print_usage(p, c, final=True)
            return await _finalize_answer(content or "")
        except Exception as e:
            print(f"⚠️ 最终回答生成失败：{e}")

    _print_usage(final=True)
    return "抱歉，象象的搜索出了点问题，请稍后再试~"


# ========== 反思追踪器 ==========
# ==================================


async def run_loop(ctx: AppContext, voice: str = DEFAULT_VOICE, mode: str = 'keyboard'):
    """统一对话主循环。
    mode='keyboard': 键盘输入 + 可选 TTS 播报
    mode='voice':    全双工语音（麦克风+打断+键盘兜底）
    """
    # Python 3.14 + edge_tts aiohttp 兼容：取消时连接清理慢，忽略悬空 Task 警告
    loop = asyncio.get_running_loop()
    def _filter_handler(loop, context):
        msg = context.get('message', '')
        if 'was destroyed but it is pending' in msg:
            return
        loop.default_exception_handler(context)
    loop.set_exception_handler(_filter_handler)
    mode = mode.lower()
    is_voice = (mode == 'voice')
    current_date = datetime.now().strftime('%Y年%m月%d日')

    # ── 模式说明 ──
    if is_voice:
        print('[Bot] 象象智能助手 — 全双工语音模式')
        print('   - 语音打断：AI 说话时直接说话即可打断')
        print('   - 键盘输入：随时按 Enter 打字（语音+键盘双通道）')
    else:
        print('[Bot] 象象智能助手已启动（支持语音中断，按 Ctrl+C 停止播报）')

    print(f'   - 记忆最近 {MAX_TURNS} 轮对话，历史回答已压缩')

    # ── 语音模式专用初始化 ──
    audio_proc = None
    engine = None
    keyboard_done = threading.Event()
    kb_thread = None

    if is_voice:
        audio_proc = AudioInputProcessor()
        ctx.audio_processor = audio_proc
        mic_ok = audio_proc.start_mic()
        engine = VoiceInteractionEngine(audio_proc)
        ctx.voice_engine = engine
        if mic_ok:
            print(f'   - 语音：{voice.lower()}')
            kb_thread = threading.Thread(
                target=_make_keyboard_listener(audio_proc, keyboard_done), daemon=True
            )
            kb_thread.start()
        else:
            print('   - ⚠️ 语音输入不可用，使用键盘输入模式')
    else:
        voice_lower = voice.lower()
        if voice_lower in ('conan', 'yunxi', 'kelan'):
            voice_desc = '柯南音色（阳光少年，语速略快）'
        elif voice_lower in ('male', 'yunyang', 'yunfeng', 'yunhao', 'yunjian'):
            voice_desc = '专业男声'
        elif voice_lower in ('female', 'xiaoxiao', 'xiaoyi', 'xiaochen', 'xiaohan'):
            voice_desc = '温暖女声'
        else:
            voice_desc = voice_lower
        print(f'   - 语音：{voice_lower} - {voice_desc}')
        print('   - 输入 quit 或 exit 退出\n')

    _load_rag_index()

    if ctx.tracker is None:
        ctx.tracker = ReflectionTracker()
    tracker = ctx.tracker
    all_topics = ctx.all_topics
    messages = [{'role': 'system', 'content': get_system_prompt(current_date)}] + load_memory()

    # ── TTS 预热 ──
    warm_voice_name = VOICE_OPTIONS.get(voice.lower(), VOICE_OPTIONS[DEFAULT_VOICE])
    warm_rate = '+25%' if voice.lower() in ('conan', 'yunxi', 'kelan') else '+0%'
    warm_pitch = '+8Hz' if voice.lower() in ('conan', 'yunxi', 'kelan') else '+0Hz'
    await _warm_up_tts(warm_voice_name, warm_rate, warm_pitch)

    # ── 主循环 ──
    if is_voice:
        print()
        print('=' * 50)
        print('🎤 象象已就绪 — 直接说话或按 Enter 打字...')
        print('=' * 50)
        print()

    last_reply = None  # 跨轮持久化，用于反馈检测

    while True:
        try:
            # ──── ⓪ 配置热更新检查 ────
            ctx.check_config()

            # ──── ① 获取用户输入 ────
            if is_voice and engine:
                engine.state = VoiceState.IDLE
                user_input = await engine.get_user_input()
            else:
                loop = asyncio.get_running_loop()

                def _read_input():
                    """多行读取：粘贴时自动合并多行，正常打字时单行返回。"""
                    first = input('🧑 你：')
                    try:
                        import msvcrt
                        if not msvcrt.kbhit():
                            return first
                        # 只读第一批立即可用的字符，不轮询等待
                        lines = []
                        buf = []
                        deadline = time.time() + 0.05  # 50ms 足够粘贴缓冲区填满
                        while time.time() < deadline:
                            if msvcrt.kbhit():
                                ch = msvcrt.getch()
                                if ch in (b'\r', b'\n'):
                                    if buf:
                                        lines.append(''.join(buf))
                                        buf = []
                                elif ch == b'\x1a':
                                    break
                                else:
                                    buf.append(ch.decode('utf-8', errors='replace'))
                            else:
                                break  # 没数据就立即返回，不空等
                        if buf:
                            lines.append(''.join(buf))
                        if lines:
                            extra = '\n'.join(l for l in lines if l.strip())
                            if extra:
                                return first + '\n' + extra
                    except ImportError:
                        pass
                    return first

                raw = await loop.run_in_executor(None, _read_input)
                user_input = raw.strip() if raw else None

            if not user_input:
                continue
            if user_input.lower() in ('quit', 'exit'):
                print()
                print('📋 ───── 对话总结 ─────')
                print(f'   {tracker.summary()}')
                if all_topics:
                    print(f"   涉及话题：{'、'.join(list(all_topics)[:5])}")
                tracker.save_learning_log()
                print('👋 象象：再见啦，下次见！')
                save_memory(messages)
                break

            # ──── ①.5 用户反馈记录 ────
            record_user_feedback(user_input, last_reply or "", ctx.tool_results)

            # ──── ② 感知 + 反思 ────
            feedback_signal = tracker.check_feedback(user_input)
            if feedback_signal and DEBUG_SEARCH:
                print(f'[DEBUG 反思] 用户不满信号: {feedback_signal}')

            chat_history = [m for m in messages if m['role'] in ('user', 'assistant')]
            perception = await perceive(user_input, chat_history, current_date)

            if perception['topic_keywords']:
                all_topics.update(perception['topic_keywords'])
                strategy = tracker.update_topic(perception['topic_keywords'])
                if strategy == 'deep_search':
                    print(f'🌀 深度搜索模式：连续 {tracker.topic_streak} 轮同话题 → 尝试多角度搜索')

            # ── 动态系统提示 ──
            system_prompt = get_system_prompt(current_date, perception)
            # RAG：注入之前读过的文件相关片段
            rag_snippets = search_rag(user_input, top_k=3)
            if rag_snippets:
                system_prompt += "\n【文件记忆（之前读取过的文件相关片段）】\n" + "\n".join(rag_snippets)
            strategy_hint = tracker.get_strategy_hint()
            if strategy_hint:
                system_prompt += '\n' + strategy_hint
            messages[0] = {'role': 'system', 'content': system_prompt}

            enhanced_input = (
                f'[需要实时信息] {user_input}' if perception['needs_search'] else user_input
            )
            messages.append({'role': 'user', 'content': enhanced_input})

            # ──── ③ THINKING → SPEAKING 流式 + TTS ────
            if is_voice and engine:
                engine.state = VoiceState.THINKING

            reply_chunks: List[str] = []
            tts_buffer = ''
            tts_last_flush = 0.0
            tts_queue: Optional[asyncio.Queue] = None
            reply = None

            async def on_sentence_unified(sentence: str):
                nonlocal tts_buffer, tts_last_flush
                # 元叙述检测：跳过 LLM 的"我在查""让我先"等思考过程，只播正文
                _meta_patterns = re.compile(
                    r'^(好的[，～~]?\s*(我|象象)|'
                    r'让我|我先|我马上|我帮|我正在|我重新|'
                    r'正在为|请稍|稍等|先查|先搜|先看|'
                    r'马上[去就]|这就[去给]|立刻)'
                )
                if not hasattr(on_sentence_unified, '_tts_started'):
                    on_sentence_unified._tts_started = False
                # 第一句非元叙述触发语音开始
                if not on_sentence_unified._tts_started:
                    reply_chunks.append(sentence)  # 记录但不送语音
                    if _meta_patterns.match(sentence.strip()):
                        print(sentence, end='', flush=True)
                        return
                    on_sentence_unified._tts_started = True

                reply_chunks.append(sentence)
                print(sentence, end='', flush=True)
                tts_buffer += sentence
                loop_obj = asyncio.get_running_loop()
                elapsed = loop_obj.time() - tts_last_flush if tts_last_flush else 99
                buf = tts_buffer.strip()
                buf_len = len(buf)
                has_punct = bool(re.search(r'[。！？.!?]', buf))
                if (has_punct and buf_len >= 6) or buf_len >= 80 or (buf_len >= 5 and elapsed > 0.3):
                    if tts_queue is not None:
                        on_sentence_unified._enqueued_chars = getattr(on_sentence_unified, '_enqueued_chars', 0) + len(buf)
                        await tts_queue.put(buf)
                        tts_buffer = ''
                        tts_last_flush = loop_obj.time()

            async def _tts_consumer_unified(queue: asyncio.Queue):
                """TTS 消费者。get_nowait 轮询 + speak 超时，防止 edge_tts 网络阻塞。"""
                segments_played = 0
                _sentinel_seen = False
                try:
                    while True:
                        try:
                            text = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            if _sentinel_seen:
                                break
                            await asyncio.sleep(0.02)
                            continue

                        if text is None:
                            queue.task_done()
                            _sentinel_seen = True
                            continue
                        if ctx.stop_playback:
                            queue.task_done()
                            continue
                        parts = [text]
                        queue.task_done()
                        while True:
                            try:
                                more = queue.get_nowait()
                                if more is None:
                                    queue.task_done()
                                    _sentinel_seen = True
                                    break
                                if ctx.stop_playback:
                                    queue.task_done()
                                    continue
                                parts.append(more)
                                queue.task_done()
                            except asyncio.QueueEmpty:
                                break
                        merged = ''.join(parts).strip()
                        if not merged:
                            continue
                        if is_voice and engine and engine.check_interruption():
                            ctx.stop_playback = True
                            print('\n🔊 检测到打断，立即停止播报')
                            continue
                        segments_played += 1
                        on_sentence_unified._played_chars = getattr(on_sentence_unified, '_played_chars', 0) + len(merged)
                        try:
                            # speak() 内部已分离：下载 30s 超时，播放无超时
                            await speak(ctx, merged, voice_key=voice)
                            if is_voice and engine and engine.check_interruption():
                                ctx.stop_playback = True
                        except asyncio.CancelledError:
                            break
                        except Exception as e:
                            if DEBUG_TTS:
                                print(f'[DEBUG] TTS 异常: {type(e).__name__}')
                except asyncio.CancelledError:
                    pass
                # 兜底遗留段落
                leftover = []
                for _ in range(20):
                    try:
                        t = queue.get_nowait()
                        if t is None:
                            queue.task_done()
                            break
                        if not ctx.stop_playback:
                            leftover.append(t)
                        queue.task_done()
                    except asyncio.QueueEmpty:
                        break
                if leftover and not ctx.stop_playback:
                    leftover_text = ''.join(leftover).strip()
                    try:
                        await speak(ctx, leftover_text, voice_key=voice)
                        segments_played += 1
                        on_sentence_unified._played_chars = getattr(on_sentence_unified, '_played_chars', 0) + len(leftover_text)
                    except Exception:
                        pass
                # 诊断：按字数对比，排除合并干扰
                _enq_c = getattr(on_sentence_unified, '_enqueued_chars', 0)
                _ply_c = getattr(on_sentence_unified, '_played_chars', 0)
                if _enq_c > 0 and _ply_c < _enq_c:
                    print(f'\n[TTS] 入队 {_enq_c} 字，播放 {_ply_c} 字，差 {_enq_c - _ply_c} 字')

            print('🐘 象象：', end='', flush=True)

            ctx.stop_playback = False
            tts_queue = asyncio.Queue()
            tts_consumer_task = asyncio.create_task(_tts_consumer_unified(tts_queue))

            # ── 意图路由：预取 strict 工具，省掉工具决策+自检 ──
            pre_fetch = route_intent(user_input)
            reply = None

            _orig_sys = messages[0]["content"] if messages else ""
            if pre_fetch:
                reply = await _fast_answer(
                    ctx, messages, pre_fetch,
                    current_date=current_date, on_sentence=on_sentence_unified
                )
                if reply is None:
                    if messages:
                        messages[0]["content"] = _orig_sys
                    ctx.current_mode = "free"

            if reply is None:
                reply = await chat_with_tools(
                    ctx, messages, current_date=current_date, on_sentence=on_sentence_unified
                )

            if is_voice and engine:
                engine.state = VoiceState.SPEAKING

            # ── 统一正则校验（快速通道和标准通道都走） ──
            if reply and ctx.current_mode in ("strict", "advisory"):
                warning = validate_numeric_facts(reply, ctx.tool_results, ctx.current_mode)
                if warning:
                    print(f"\n⚠️ [数值校验] {warning}")

            # 冲刷 TTS 缓冲区 + 等待播完
            remaining = tts_buffer.strip()
            if remaining and not ctx.stop_playback:
                on_sentence_unified._enqueued_chars = getattr(on_sentence_unified, '_enqueued_chars', 0) + len(remaining)
                await tts_queue.put(remaining)
            await tts_queue.put(None)
            try:
                await asyncio.wait_for(tts_consumer_task, timeout=600)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

            # 更新引擎状态
            if is_voice and engine:
                engine.state = VoiceState.INTERRUPTED if ctx.stop_playback else VoiceState.IDLE

            # ──── ④ 收尾处理 ────
            if reply:
                tracker.end_turn()
                clean_reply = reply.replace('【历史回答，可能已过时】', '').strip()
                if perception['needs_search']:
                    search_ok = '未找到' not in reply and '搜索失败' not in reply
                    tracker.mark_search_result(search_ok)
                if reply_chunks:
                    print()
                else:
                    print(clean_reply)
                messages.append({'role': 'assistant', 'content': clean_reply})
                messages = prune_messages(messages)
                last_reply = clean_reply  # 保存供下一轮反馈检测
                # 后台保存记忆（文件 I/O），不阻塞下一轮输入
                _bg_msgs = messages.copy()
                asyncio.create_task(asyncio.to_thread(save_memory, _bg_msgs))
                if is_voice and engine and engine.state == VoiceState.INTERRUPTED:
                    print('🔊 已被打断，象象正在听你说话...\n')
                    ctx.stop_playback = False
                    if audio_proc:
                        audio_proc.flush_audio_queue()
                elif not clean_reply.startswith('抱歉'):
                    status = '✅\n' if not ctx.stop_playback else '⏹️ 语音播报已停止\n'
                    print(status)
            else:
                tracker.end_turn()
                print('（未获取到回答）')

        except KeyboardInterrupt:
            if (
                ctx.current_playback_proc is not None
                and ctx.current_playback_proc.returncode is None
            ):
                ctx.stop_playback = True
                # 1. 终止 ffplay 进程
                if ctx.current_playback_proc:
                    ctx.current_playback_proc.terminate()
                    try:
                        await asyncio.wait_for(ctx.current_playback_proc.wait(), timeout=1)
                    except (asyncio.TimeoutError, Exception):
                        try:
                            ctx.current_playback_proc.kill()
                            await ctx.current_playback_proc.wait()
                        except Exception:
                            pass
                # 2. 发 sentinel 让消费者自然退出（轮询模式，零 Future）
                _local_vars = locals()
                tq = _local_vars.get('tts_queue')
                consumer = _local_vars.get('tts_consumer_task')
                if tq is not None:
                    try:
                        tq.put_nowait(None)  # sentinel
                    except asyncio.QueueFull:
                        pass
                if consumer is not None and not consumer.done():
                    try:
                        await asyncio.wait_for(consumer, timeout=3)
                    except (asyncio.TimeoutError, Exception):
                        consumer.cancel()
                        try:
                            await asyncio.wait_for(consumer, timeout=5)
                        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                            pass
                # 3. 清空残留
                if tq is not None:
                    for _ in range(50):
                        try:
                            tq.get_nowait()
                            tq.task_done()
                        except asyncio.QueueEmpty:
                            break
                ctx.current_playback_proc = None
                print('\n⏹️ 语音播报已停止，可以继续说话')
                continue
            else:
                # 没有在播报，发送 sentinel 自然退出
                _lv = locals()
                tq = _lv.get('tts_queue')
                consumer = _lv.get('tts_consumer_task')
                if tq is not None:
                    try: tq.put_nowait(None)
                    except asyncio.QueueFull: pass
                if consumer is not None and not consumer.done():
                    try:
                        await asyncio.wait_for(consumer, timeout=3)
                    except (asyncio.TimeoutError, Exception):
                        consumer.cancel()
                        try:
                            await asyncio.wait_for(consumer, timeout=5)
                        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                            pass
                print('\n👋 象象：用户中断，再见！')
                keyboard_done.set()
                save_memory(messages)
                break
        except Exception as e:
            print(f'❌ 出错：{type(e).__name__} - {e}')
            continue

    # 清理
    keyboard_done.set()
    if audio_proc:
        audio_proc.stop_mic()


def _make_keyboard_listener(audio_proc: AudioInputProcessor, done: threading.Event):
    """工厂函数：创建后台键盘监听线程的 target。"""
    def _listener():
        while not done.is_set():
            try:
                text = input()
                if text.strip():
                    audio_proc.set_keyboard_text(text.strip())
            except (EOFError, OSError):
                break
            except Exception:
                break
    return _listener


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="象象智能助手"
    )
    parser.add_argument("--no-voice", action="store_true", help="关闭语音播报")
    parser.add_argument("--stats", action="store_true", help="输出错误日志和反馈统计后退出")
    parser.add_argument(
        "--voice-input", action="store_true",
        help="启用语音输入模式（需要麦克风 + Vosk 中文模型）"
    )
    parser.add_argument(
        "--vosk-model", type=str, default=VOSK_MODEL_PATH,
        help=f"Vosk 中文模型路径（默认: {VOSK_MODEL_PATH}）"
    )
    args = parser.parse_args()

    if args.stats:
        print_stats()
        sys.exit(0)

    if args.no_voice:
        os.environ["VOICE_ENABLED"] = "0"

    try:
        ctx = AppContext()
        mode = 'voice' if args.voice_input else 'keyboard'
        asyncio.run(run_loop(ctx, voice='female', mode=mode))
    except KeyboardInterrupt:
        print("\n👋 程序安全退出。")
        sys.exit(0)