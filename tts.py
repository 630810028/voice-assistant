"""xiangxiang TTS module"""
import sys, os, asyncio, tempfile, json, re, subprocess, shutil, time, enum, queue, threading, collections
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path

import edge_tts
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from config import (
    AppContext, VOICE_OPTIONS, DEFAULT_VOICE, DEBUG_TTS, TTS_SPEAK_TIMEOUT,
    _HAS_SOUNDDEVICE, _HAS_WEBRTCVAD, _HAS_VOSK,
    AUDIO_SAMPLE_RATE, AUDIO_CHUNK_MS, VAD_AGGRESSIVENESS, VAD_SILENCE_TIMEOUT,
    VOSK_MODEL_PATH,
)
from config import clean_markdown, sanitize_tts_text

# 可选依赖（语音输入）
try:
    import sounddevice as sd
except ImportError:
    sd = None
try:
    import webrtcvad
except ImportError:
    webrtcvad = None
try:
    import vosk
except ImportError:
    vosk = None

# ========== 语音交互状态机 ==========

class VoiceState(enum.Enum):
    """全双工语音交互状态"""
    IDLE = "idle"               # 空闲，等待唤醒
    LISTENING = "listening"     # 正在听用户说话
    THINKING = "thinking"       # LLM 处理中
    SPEAKING = "speaking"       # AI 正在说话（同时监听打断）
    INTERRUPTED = "interrupted" # 用户打断了 AI


class AudioInputProcessor:
    """音频输入处理器：麦克风采集 + VAD 语音检测 + Vosk ASR 识别。

    设计要点：
    - webrtcvad 做轻量 VAD（每 30ms 判断一次是否有语音）
    - Vosk 做端到端 ASR（内置更精准的 VAD 用于句子切分）
    - 键盘输入始终可用（按 Enter 直接输入文字）
    - 无麦克风时自动降级为纯键盘模式
    """

    def __init__(self, vosk_model_path: Optional[str] = None):
        if vosk_model_path is None:
            vosk_model_path = VOSK_MODEL_PATH  # 运行时读取，允许命令行覆盖
        self.sample_rate = AUDIO_SAMPLE_RATE
        self.chunk_ms = AUDIO_CHUNK_MS
        self.chunk_size = int(self.sample_rate * self.chunk_ms / 1000)  # 每帧采样数

        # ── VAD 初始化 ──
        self.vad: Optional[webrtcvad.Vad] = None
        if _HAS_WEBRTCVAD:
            self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)

        # ── Vosk ASR 初始化 ──
        self.recognizer: Optional[vosk.KaldiRecognizer] = None
        self._vosk_ok = False
        if _HAS_VOSK and os.path.isdir(vosk_model_path):
            try:
                model = vosk.Model(vosk_model_path)
                self.recognizer = vosk.KaldiRecognizer(model, self.sample_rate)
                self.recognizer.SetWords(True)
                self._vosk_ok = True
            except Exception as e:
                print(f"⚠️ Vosk 模型加载失败 ({vosk_model_path}): {e}")
        elif _HAS_VOSK:
            print(f"⚠️ Vosk 模型未找到: {vosk_model_path}")
            print(f"   请下载中文模型：https://alphacephei.com/vosk/models")
            print(f"   解压到当前目录，或设置环境变量 VOSK_MODEL_PATH")

        # ── 音频缓冲队列（线程安全） ──
        self.audio_queue: queue.Queue = queue.Queue()
        self._stream: Optional[sd.InputStream] = None
        self._running = False

        # ── VAD 状态 ──
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_per_second = 1000 / self.chunk_ms
        self._silence_threshold = int(VAD_SILENCE_TIMEOUT * self._frames_per_second)

        # ── 键盘输入缓冲 ──
        self._keyboard_text: Optional[str] = None
        self._keyboard_lock = threading.Lock()

    # ──────── 麦克风采集 ────────

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        """sounddevice 回调：将音频帧放入队列（后台线程调用）"""
        if status and DEBUG_TTS:
            print(f"[DEBUG 音频] 采集状态: {status}")
        if self._running:
            self.audio_queue.put(indata.copy().tobytes())

    def start_mic(self) -> bool:
        """启动麦克风采集。返回 True 表示启动成功。"""
        if not _HAS_SOUNDDEVICE:
            print("⚠️ sounddevice 未安装，使用键盘输入模式")
            return False
        if self._running:
            return True
        try:
            # 自动选择第一个有输入通道的设备
            device_id = None
            try:
                devices = sd.query_devices()
                for i, d in enumerate(devices):
                    if d['max_input_channels'] > 0:
                        device_id = i
                        if DEBUG_TTS:
                            print(f"[DEBUG 音频] 自动选择输入设备 [{i}]: {d['name']}")
                        break
            except Exception:
                pass

            self._running = True
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.int16,
                blocksize=self.chunk_size,
                callback=self._audio_callback,
                device=device_id,
            )
            self._stream.start()
            if DEBUG_TTS:
                print(f"[DEBUG 音频] 麦克风已启动 ({self.sample_rate}Hz, {self.chunk_ms}ms/chunk)")
            return True
        except Exception as e:
            print(f"⚠️ 麦克风启动失败: {e}，使用键盘输入模式")
            self._running = False
            return False

    def stop_mic(self):
        """停止麦克风采集。"""
        self._running = False
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    # ──────── VAD 语音活动检测 ────────

    def is_speech(self, audio_bytes: bytes) -> bool:
        """判断单帧音频是否包含语音。无 VAD 时始终返回 True。"""
        if not self.vad:
            return True  # 无 VAD 时假设一直在说话，靠 Vosk 自己的 VAD 切句
        try:
            return self.vad.is_speech(audio_bytes, self.sample_rate)
        except Exception:
            return True

    def detect_speech_start(self, timeout: float = 0.1) -> bool:
        """非阻塞检查是否有语音开始。返回 True 表示检测到语音。"""
        if not self.vad:
            # 无 VAD：队列里有足够数据就算开始
            return self.audio_queue.qsize() >= 10
        # 直接用内部 deque 查看，不取出不重排
        with self.audio_queue.mutex:
            if not self.audio_queue.queue:
                return False
            chunk = self.audio_queue.queue[0]
        return self.is_speech(chunk)

    # ──────── ASR 识别 ────────

    def _drain_audio(self, max_chunks: int = 200) -> bytes:
        """从队列中取出最多 max_chunks 帧音频数据。"""
        chunks = []
        for _ in range(max_chunks):
            try:
                chunks.append(self.audio_queue.get_nowait())
            except queue.Empty:
                break
        return b"".join(chunks)

    async def collect_utterance(
        self,
        max_duration: float = 15.0,
        on_partial: Optional[Callable[[str], None]] = None,
    ) -> Optional[str]:
        """采集一段完整语音直到静音超时，返回 ASR 结果。

        返回 None 表示未检测到有效语音（超时或噪音）。
        有 Vosk 时用其内置 VAD 判断句子边界；纯 VAD 时靠 webrtcvad 判定静音超时。
        """
        if not self._running:
            return None

        loop = asyncio.get_running_loop()
        start_time = loop.time()
        has_speech = False
        last_speech_time = loop.time()
        all_audio = bytearray()

        # 重置 Vosk recognizer 状态（Reset 比重建 Model 轻量得多）
        if self.recognizer and self._vosk_ok:
            self.recognizer.Reset()

        while True:
            elapsed = loop.time() - start_time
            silence_dur = loop.time() - last_speech_time

            # 获取音频帧（一次只取 5 帧=150ms，减少缓冲延迟）
            audio_bytes = self._drain_audio(5)
            if not audio_bytes:
                await asyncio.sleep(0.01)
                # 超时退出
                if elapsed > max_duration:
                    break
                if has_speech and silence_dur > VAD_SILENCE_TIMEOUT + 0.5:
                    break
                continue

            all_audio.extend(audio_bytes)

            # ── VAD 判断 ──
            is_speech_frame = False
            # 对每帧做 VAD（webrtcvad 只接受 10/20/30ms 帧）
            frame_size = self.chunk_size * 2  # int16 = 2 bytes per sample
            for offset in range(0, len(audio_bytes), frame_size):
                frame = audio_bytes[offset:offset + frame_size]
                if len(frame) == frame_size:
                    if self.is_speech(frame):
                        is_speech_frame = True
                        last_speech_time = loop.time()
                        has_speech = True
                        break

            # ── 检查静音超时 ──
            if has_speech and silence_dur > VAD_SILENCE_TIMEOUT:
                break

            # ── 实时部分结果 + 句子切分 ──
            if self.recognizer and self._vosk_ok and has_speech:
                try:
                    partial = json.loads(self.recognizer.PartialResult())
                    partial_text = partial.get("partial", "").strip()
                    if partial_text and on_partial:
                        on_partial(partial_text)
                    # Vosk 内置断句：检测到完整句子就提前结束，不等静音超时
                    if self.recognizer.AcceptWaveform(audio_bytes):
                        if DEBUG_TTS:
                            print(f"[DEBUG ASR] Vosk 检测到句子边界，提前结束采集")
                        break
                except Exception:
                    pass

        if not has_speech:
            return None

        # ── 用 Vosk 做最终识别 ──
        if self.recognizer and self._vosk_ok:
            try:
                # 强制结束当前句子
                result_json = self.recognizer.FinalResult()
                result = json.loads(result_json)
                text = result.get("text", "").strip()
                if text:
                    return text
            except Exception as e:
                if DEBUG_TTS:
                    print(f"[DEBUG ASR] Vosk FinalResult 异常: {e}")

        # ── 降级：Vosk 失败则返回 None，走键盘输入 ──
        return None

    # ──────── 语音打断检测（用于 AI 说话时的 barge-in） ────────

    def is_user_interrupting(self) -> bool:
        """非阻塞检查是否有用户在说话（用于 barge-in）。
        快速判断：队列中有语音帧连续 >= 3 帧即为打断。
        """
        if not self._running:
            return False

        min_interrupt_frames = 3
        speech_count = 0
        # 直接用内部 deque 查看，不取出不重排
        with self.audio_queue.mutex:
            items = list(self.audio_queue.queue)[:10]
        for chunk in items:
            if self.is_speech(chunk):
                speech_count += 1
                if speech_count >= min_interrupt_frames:
                    return True
            else:
                speech_count = 0

        return False

    def flush_audio_queue(self):
        """清空音频缓冲队列（打断后丢弃残余音频）。"""
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    # ──────── 键盘输入（异步兼容） ────────

    def set_keyboard_text(self, text: str):
        """设置键盘输入文本（从另一个线程调用）。"""
        with self._keyboard_lock:
            self._keyboard_text = text

    def get_keyboard_text(self) -> Optional[str]:
        """获取并清除键盘输入文本。"""
        with self._keyboard_lock:
            text = self._keyboard_text
            self._keyboard_text = None
            return text


class VoiceInteractionEngine:
    """全双工语音交互引擎：协调听→想→说→打断的完整循环。

    核心状态转换：
        IDLE ──(检测到语音)──→ LISTENING
        LISTENING ──(ASR完成)──→ THINKING
        THINKING ──(LLM首token)──→ SPEAKING
        SPEAKING ──(播放完毕)──→ IDLE
        SPEAKING ──(用户打断)──→ INTERRUPTED
        INTERRUPTED ──→ LISTENING
    """

    def __init__(self, audio_processor: AudioInputProcessor):
        self.ap = audio_processor
        self.state = VoiceState.IDLE
        self.current_utterance: Optional[str] = None
        self._stop_current_speech: Optional[Callable[[], None]] = None

    def set_speech_stop_callback(self, cb: Callable[[], None]):
        """设置回调，用于从外部停止 TTS 播放。"""
        self._stop_current_speech = cb

    async def get_user_input(self) -> Optional[str]:
        """获取用户输入：优先语音，降级键盘。返回用户文本或 None。"""
        # 1. 先检查键盘输入（支持随时打字）
        kb = self.ap.get_keyboard_text()
        if kb:
            self.state = VoiceState.IDLE
            return kb

        # 2. 等待语音输入
        if not self.ap._running:
            # 麦克风未启动，阻塞等待键盘输入
            text = await asyncio.get_running_loop().run_in_executor(
                None, input, "🧑 你："
            )
            return text.strip() if text else None

        # 3. 语音唤醒循环
        self.state = VoiceState.IDLE
        # 清空 LLM/TTS 阶段积压的静音帧，让新语音能被快速检测到
        self.ap.flush_audio_queue()
        print("\r🎤 象象正在听...（说话或按 Enter 打字）", end="", flush=True)

        while True:
            # 检查键盘输入
            kb = self.ap.get_keyboard_text()
            if kb:
                print(f"\r🧑 你（键盘）：{kb}                    ")
                self.state = VoiceState.IDLE
                return kb

            # 检查语音开始
            if self.ap.detect_speech_start():
                self.state = VoiceState.LISTENING
                print(f"\r🎤 正在听...                              ", end="", flush=True)
                utterance = await self.ap.collect_utterance(
                    on_partial=lambda text: print(
                        f"\r🎤 识别中: {text[:40]}...", end="", flush=True
                    ) if text else None
                )
                # 识别完成后立即清空队列，防止残留/后续噪音触发误打断
                self.ap.flush_audio_queue()
                if utterance:
                    print(f"\r🧑 你（语音）：{utterance}                    ")
                    self.current_utterance = utterance
                    return utterance
                else:
                    # 未识别到有效语音，回到等待状态
                    print(f"\r🎤 象象正在听...（说话或按 Enter 打字）", end="", flush=True)
                    continue

            await asyncio.sleep(0.02)

    def check_interruption(self) -> bool:
        """检查用户在 AI 说话时是否打断。"""
        if not self.ap._running:
            return False

        # 检查键盘（Ctrl+C 由 KeyboardInterrupt 处理；这里检查 Enter 输入打断文本）
        kb = self.ap.get_keyboard_text()
        if kb:
            self.current_utterance = kb
            return True

        # 检查语音打断
        if self.ap.is_user_interrupting():
            self.ap.flush_audio_queue()
            return True

        return False

    def stop_speech(self, ctx: "AppContext"):
        """停止当前 TTS 播放。"""
        ctx.stop_playback = True
        if self._stop_current_speech:
            self._stop_current_speech()

# ==========================================
# ========== 增强版语音播放（支持中断） ==========
async def _start_ffplay(ctx: "AppContext", ffplay_path: str, mp3_path: str) -> Optional[asyncio.subprocess.Process]:
    """启动 ffplay 进程播放音频文件。"""
    proc = await asyncio.create_subprocess_exec(
        ffplay_path, "-nodisp", "-autoexit", "-loglevel", "quiet", mp3_path,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    ctx.current_playback_proc = proc
    return proc


async def _stream_with_ffplay_file(ctx: "AppContext", clean_text: str, voice_name: str, rate: str, pitch: str,
                                    ffplay_path: str) -> bool:
    """边下载边播放。下载 30s 超时防网络卡死，启播后播放无超时。"""
    mp3_path = None
    proc = None
    try:
        fd, mp3_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)

        communicate = edge_tts.Communicate(clean_text, voice=voice_name, rate=rate, pitch=pitch)

        f_started = False

        async def _download_loop(f):
            """下载循环（可超时取消）。返回是否完成下载。"""
            async for chunk in communicate.stream():
                if ctx.stop_playback:
                    return False
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                    f.flush()
                    nonlocal f_started, proc
                    if not f_started and os.path.getsize(mp3_path) >= 4096:
                        if DEBUG_TTS:
                            print(f"[DEBUG] 已写入 {os.path.getsize(mp3_path)} 字节，启动 ffplay")
                        proc = await _start_ffplay(ctx, ffplay_path, mp3_path)
                        f_started = True
            return True  # 下载完成

        with open(mp3_path, 'wb') as f:
            # 下载：30s 超时，防止 edge_tts 网络阻塞
            dl_complete = False
            try:
                dl_complete = await asyncio.wait_for(_download_loop(f), timeout=30)
            except asyncio.TimeoutError:
                if DEBUG_TTS:
                    print("[DEBUG] edge_tts 下载超时(30s)，使用已下载部分播放")
            except asyncio.CancelledError:
                if proc and proc.returncode is None:
                    proc.kill()
                return False

            # 如果下载完成但 ffplay 还没启动（文件太小），现在启动
            if dl_complete and not f_started and not ctx.stop_playback:
                if os.path.getsize(mp3_path) > 0:
                    proc = await _start_ffplay(ctx, ffplay_path, mp3_path)
                    f_started = True

            f.flush()

        # 等待 ffplay 播完（无超时——本地播放不会卡死）
        if proc and proc.returncode is None:
            if ctx.stop_playback:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1)
                except asyncio.TimeoutError:
                    proc.kill()
                return False
            await proc.wait()
            return proc.returncode == 0

        return False

    except asyncio.CancelledError:
        if proc and proc.returncode is None:
            proc.kill()
        return False
    except Exception as e:
        if DEBUG_TTS:
            print(f"[DEBUG] 流式播放异常: {type(e).__name__}: {e}")
        if proc and proc.returncode is None:
            proc.kill()
        return False
    finally:
        ctx.current_playback_proc = None
        if mp3_path and os.path.exists(mp3_path):
            try:
                os.unlink(mp3_path)
            except:
                pass

async def _play_file_fallback(ctx: "AppContext", clean_text: str, voice_name: str, rate: str, pitch: str,
                              ffplay_path: str, ffmpeg_path: str) -> bool:
    """完整下载后播放（含重试），支持中断。"""
    mp3_path = None

    # 带重试的音频下载
    for attempt in range(3):
        try:
            fd, mp3_path = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
            communicate = edge_tts.Communicate(clean_text, voice=voice_name, rate=rate, pitch=pitch)
            await communicate.save(mp3_path)
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) >= 100:
                break  # 成功
            if os.path.exists(mp3_path):
                os.unlink(mp3_path)
            mp3_path = None
            if attempt < 2:
                await asyncio.sleep(0.8 * (attempt + 1))
        except Exception:
            if mp3_path and os.path.exists(mp3_path):
                try:
                    os.unlink(mp3_path)
                except Exception:
                    pass
            mp3_path = None
            if attempt < 2:
                await asyncio.sleep(0.8 * (attempt + 1))

    if not mp3_path:
        if DEBUG_TTS:
            print("[DEBUG] 回退播放下载失败")
        return False

    try:

        if ffplay_path:
            proc = await asyncio.create_subprocess_exec(
                ffplay_path, "-nodisp", "-autoexit", "-loglevel", "quiet", mp3_path,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            ctx.current_playback_proc = proc
            # 轮询等待进程退出，同时真正监听停止标志
            try:
                while proc.returncode is None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=0.3)
                    except asyncio.TimeoutError:
                        if ctx.stop_playback:
                            proc.terminate()
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=1)
                            except asyncio.TimeoutError:
                                proc.kill()
                                await proc.wait()
                            return False
                return proc.returncode == 0
            except asyncio.CancelledError:
                proc.terminate()
                # 不 await — 取消路径中创建 Future 会导致 Task 销毁警告
                return False

        try:
            import winsound
            wav_path = tempfile.mktemp(suffix=".wav")
            cmd = [ffmpeg_path, "-i", mp3_path, "-acodec", "pcm_s16le", "-ar", "22050", wav_path, "-y"]
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True))
            if not ctx.stop_playback:
                await loop.run_in_executor(None, winsound.PlaySound, wav_path, winsound.SND_FILENAME)
            return True
        except:
            return False
    except Exception as e:
        if DEBUG_TTS:
            print(f"[DEBUG] 文件播放异常: {e}")
        return False
    finally:
        ctx.current_playback_proc = None
        if mp3_path and os.path.exists(mp3_path):
            try:
                os.unlink(mp3_path)
            except:
                pass

def _split_tts_text(text: str, max_len: int = 600) -> List[str]:
    """将长文本按句子边界分割成段，避免递归重复初始化。"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_len, len(text))
        if end < len(text):
            chunk = text[start:end]
            last_period = max(chunk.rfind('。'), chunk.rfind('！'), chunk.rfind('？'))
            if last_period != -1:
                end = start + last_period + 1
        chunks.append(text[start:end])
        start = end
    return chunks


async def _generate_audio_file(text: str, voice_name: str, rate: str, pitch: str, retries: int = 3) -> Optional[str]:
    """预生成完整音频文件（含重试+大小校验），返回 mp3 文件路径。失败返回 None。"""
    text_len = len(text)
    # 根据语速动态调整最小期望大小：+25% 语速 → 音频约 75% 大小
    _rate_mult = 0.75 if "+25%" in rate else (0.85 if "+" in rate else 1.0)
    min_size = max(200, int(text_len * 400 * _rate_mult))

    last_error = None
    last_size = 0       # 记录最后一次成功保存的文件大小（即使是截断的）
    for attempt in range(retries):
        mp3_path = None
        try:
            fd, mp3_path = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
            communicate = edge_tts.Communicate(text, voice=voice_name, rate=rate, pitch=pitch)
            await communicate.save(mp3_path)

            if not os.path.exists(mp3_path):
                if DEBUG_TTS:
                    print(f"[DEBUG] 音频文件未生成 (尝试 {attempt+1}/{retries})")
                if attempt < retries - 1:
                    await asyncio.sleep(0.8 * (attempt + 1))
                continue

            size = os.path.getsize(mp3_path)
            last_size = size
            if size < min_size:
                if DEBUG_TTS:
                    print(f"[DEBUG] 音频过小: {size} 字节 (最少期望 {min_size})，可能被截断，重试...")
                os.unlink(mp3_path)
                if attempt < retries - 1:
                    await asyncio.sleep(0.8 * (attempt + 1))
                continue

            if DEBUG_TTS:
                print(f"[DEBUG] 音频预生成完成: {size} 字节 (尝试 {attempt+1}/{retries})")
            return mp3_path

        except Exception as e:
            last_error = e
            if mp3_path and os.path.exists(mp3_path):
                try:
                    os.unlink(mp3_path)
                except Exception:
                    pass
            if attempt < retries - 1:
                if DEBUG_TTS:
                    print(f"[DEBUG] 音频生成异常 (尝试 {attempt+1}/{retries}): {type(e).__name__}，重试...")
                await asyncio.sleep(1.0 * (attempt + 1))

    # ── 所有重试耗尽，最后一次不检查大小尽力而为 ──
    # 修复：之前只在 last_error is not None 时才尝试，导致 size 检查失败时静默返回 None
    try:
        fd, mp3_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        communicate = edge_tts.Communicate(text, voice=voice_name, rate=rate, pitch=pitch)
        await communicate.save(mp3_path)
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) >= 100:
            if DEBUG_TTS:
                print(f"[DEBUG] 最终兜底成功: {os.path.getsize(mp3_path)} 字节（未校验大小）")
            return mp3_path
    except Exception as e:
        if mp3_path and os.path.exists(mp3_path):
            try:
                os.unlink(mp3_path)
            except Exception:
                pass
        if last_error is None:
            last_error = e

    print(f"⚠️ 音频生成失败：{type(last_error).__name__ if last_error else '截断'} "
          f"（期望≥{min_size}B, 实际≈{last_size}B, 文本{text_len}字）")
    return None


async def _play_mp3_with_stop(ctx: "AppContext", mp3_path: str, ffplay_path: str) -> bool:
    """播放完整 mp3 文件，同时监听停止标志。返回 True 表示完整播放。"""
    proc = await asyncio.create_subprocess_exec(
        ffplay_path, "-nodisp", "-autoexit", "-loglevel", "quiet", mp3_path,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    ctx.current_playback_proc = proc

    try:
        while proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.3)
            except asyncio.TimeoutError:
                if ctx.stop_playback:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                    return False
        return proc.returncode == 0
    except asyncio.CancelledError:
        proc.terminate()
        # 不 await — 取消路径中创建 Future 会导致 Task 销毁警告
        return False
    finally:
        ctx.current_playback_proc = None


async def _warm_up_tts(voice_name: str, rate: str, pitch: str):
    """TTS 连接预热：发送极小请求建立 edge_tts 连接，消除首次调用的冷启动延迟。"""
    try:
        fd, tmp = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        communicate = edge_tts.Communicate("预热", voice=voice_name, rate=rate, pitch=pitch)
        await communicate.save(tmp)
        if os.path.exists(tmp):
            os.unlink(tmp)
        if DEBUG_TTS:
            print("[DEBUG] TTS 连接预热完成")
    except Exception as e:
        if DEBUG_TTS:
            print(f"[DEBUG] TTS 预热失败（不影响使用）: {type(e).__name__}")


async def speak(ctx: "AppContext", text: str, voice_key: str = DEFAULT_VOICE):
    """边下载边播放。首段流式启播（下载 30s 超时），后续段预生成。播放无超时。"""
    if ctx.stop_playback or not text:
        return

    voice_key = voice_key.lower()
    voice_name = VOICE_OPTIONS.get(voice_key, VOICE_OPTIONS[DEFAULT_VOICE])
    clean_text = sanitize_tts_text(clean_markdown(text))

    rate = "+25%" if voice_key in ("conan", "yunxi", "kelan") else "+0%"
    pitch = "+8Hz" if voice_key in ("conan", "yunxi", "kelan") else "+0Hz"

    ffmpeg_path = get_ffmpeg_exe()
    ffplay_path = os.path.join(os.path.dirname(ffmpeg_path), "ffplay.exe" if sys.platform == "win32" else "ffplay")
    if not os.path.exists(ffplay_path):
        ffplay_path = shutil.which("ffplay")
    has_ffplay = ffplay_path is not None

    chunks = _split_tts_text(clean_text) if len(clean_text) > 600 else [clean_text]
    if not chunks:
        return

    if not has_ffplay:
        for chunk in chunks:
            if ctx.stop_playback:
                break
            await _play_file_fallback(ctx, chunk, voice_name, rate, pitch, None, ffmpeg_path)
        return

    # 单段：边下载边播
    if len(chunks) == 1:
        await _stream_with_ffplay_file(ctx, chunks[0], voice_name, rate, pitch, ffplay_path)
        return

    # 多段：首段边下边播 + 后台预生成后续段
    stream_task = asyncio.create_task(
        _stream_with_ffplay_file(ctx, chunks[0], voice_name, rate, pitch, ffplay_path)
    )
    gen_task = asyncio.create_task(
        _generate_audio_file(chunks[1], voice_name, rate, pitch)
    )

    await stream_task
    if ctx.stop_playback:
        gen_task.cancel()
        return

    next_audio = await gen_task
    for i in range(1, len(chunks)):
        if ctx.stop_playback:
            if next_audio and os.path.exists(next_audio):
                os.unlink(next_audio)
            break

        current = next_audio
        next_audio = None

        # 后台预下载下一段
        dl_task = None
        if i + 1 < len(chunks):
            dl_task = asyncio.create_task(
                _generate_audio_file(chunks[i + 1], voice_name, rate, pitch)
            )

        # 播放当前段（预生成文件，无超时）
        if current:
            await _play_mp3_with_stop(ctx, current, ffplay_path)
            try: os.unlink(current)
            except Exception: pass

        # 等待下一段下载
        if dl_task:
            try:
                next_audio = await asyncio.wait_for(dl_task, timeout=30)
            except (asyncio.TimeoutError, Exception):
                next_audio = None

# ---------- 对话核心（含准确性增强）----------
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
        description="象象智能助手 — 会思考、能执行、可反思的 AI 伙伴"
    )
    parser.add_argument("--no-voice", action="store_true", help="关闭语音播报（TTS）")
    parser.add_argument("--voice", type=str, default=DEFAULT_VOICE, help="选择播报语音音色")
    parser.add_argument(
        "--voice-input", action="store_true",
        help="启用语音输入模式（需要麦克风 + Vosk 中文模型）"
    )
    parser.add_argument(
        "--vosk-model", type=str, default=VOSK_MODEL_PATH,
        help=f"Vosk 中文模型路径（默认: {VOSK_MODEL_PATH}）"
    )
    args = parser.parse_args()

    voice_param = args.voice.lower()
    if voice_param not in VOICE_OPTIONS:
        print(f"❌ 无效的语音选项：{args.voice}")
        print(f"   可用语音：{', '.join(VOICE_OPTIONS.keys())}")
        sys.exit(1)

    voice_env = os.getenv("VOICE_ENABLED", "1")
    voice_enabled = (voice_env != "0") and (not args.no_voice)

    if args.no_voice:
        os.environ["VOICE_ENABLED"] = "0"
    elif not voice_enabled:
        print("ℹ️ TTS 语音播报已关闭")

    try:
        ctx = AppContext()
        mode = 'voice' if args.voice_input else 'keyboard'
        asyncio.run(run_loop(ctx, voice=voice_param, mode=mode))
    except KeyboardInterrupt:
        print("\n👋 程序安全退出。")
        sys.exit(0)