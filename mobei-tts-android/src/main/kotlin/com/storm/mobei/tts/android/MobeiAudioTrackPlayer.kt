package com.storm.mobei.tts.android

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import com.storm.mobei.tts.core.DialogueSegment
import com.storm.mobei.tts.core.MobeiRoleSplitter
import com.storm.mobei.tts.core.MobeiTtsEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

data class MobeiPlaybackState(
    val isPlaying: Boolean = false,
    val isBuffering: Boolean = false,
    val currentSegmentIndex: Int = 0,
    val totalSegments: Int = 0,
    val currentSegmentText: String = "",
    val error: String? = null,
)

/**
 * 开箱即用的 Android AudioTrack 流式播放器：
 * - 自动按小说引号分角色（旁白 / 男声 / 女声）与段落边界切句
 * - 首包流式推送 + 句末/段末自然呼吸停顿 + 4 字节对齐安全缓冲（兼容 22050Hz/24000Hz）
 */
class MobeiAudioTrackPlayer(
    private val engine: MobeiTtsEngine,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate),
) {
    private val _state = MutableStateFlow(MobeiPlaybackState())
    val state: StateFlow<MobeiPlaybackState> = _state.asStateFlow()

    private val trackLock = Any()
    private val inferMutex = Mutex()
    private val generation = AtomicLong(0L)

    @Volatile
    private var activeTrack: AudioTrack? = null
    private var playJob: Job? = null

    fun speakArticle(
        text: String,
        speakerId: Int = engine.defaultFemaleSid(),
        speed: Float = 1.0f,
    ) {
        val paragraphs = text.split('\n').map { it.trim() }.filter { it.isNotEmpty() }
        val segments = MobeiRoleSplitter.splitByRules(paragraphs)
        speakSegments(segments, speakerId, speed)
    }

    fun speakSegments(
        segments: List<DialogueSegment>,
        speakerId: Int = engine.defaultFemaleSid(),
        speed: Float = 1.0f,
    ) {
        stop()
        if (segments.isEmpty()) return
        val gen = generation.incrementAndGet()
        _state.value = MobeiPlaybackState(
            isPlaying = true,
            isBuffering = true,
            currentSegmentIndex = 0,
            totalSegments = segments.size,
            currentSegmentText = segments.first().text,
        )

        playJob = scope.launch {
            try {
                for ((idx, seg) in segments.withIndex()) {
                    if (!isActive || gen != generation.get()) break
                    val targetSid = engine.pickSpeakerForGender(speakerId, seg.gender)
                    val effSpeed = MobeiTtsEngine.expressiveSpeed(speed, seg)
                    val nextSeg = segments.getOrNull(idx + 1)
                    val tailPauseMs = MobeiTtsEngine.recommendedPauseMs(seg, nextSeg, speed)

                    _state.value = _state.value.copy(
                        isBuffering = true,
                        currentSegmentIndex = idx,
                        currentSegmentText = seg.text,
                    )

                    val channel = Channel<Pair<ShortArray, Int>>(Channel.UNLIMITED)
                    val producer = launch(Dispatchers.IO) {
                        try {
                            inferMutex.withLock {
                                engine.synthesizePcm16Streaming(
                                    text = seg.text,
                                    sid = targetSid,
                                    speed = effSpeed,
                                    shouldContinue = { isActive && gen == generation.get() },
                                ) { pcm, gap ->
                                    channel.trySend(pcm to gap)
                                }
                            }
                            channel.close()
                        } catch (t: Throwable) {
                            channel.close(t)
                        }
                    }

                    playStreamBlocking(channel, engine.sampleRate, tailPauseMs, gen)
                    producer.join()
                }
            } catch (_: CancellationException) {
                // 正常停止
            } catch (t: Throwable) {
                _state.value = _state.value.copy(error = t.message ?: "播放失败")
            } finally {
                if (gen == generation.get()) {
                    releaseTrack()
                    _state.value = _state.value.copy(isPlaying = false, isBuffering = false)
                }
            }
        }
    }

    private suspend fun playStreamBlocking(
        channel: Channel<Pair<ShortArray, Int>>,
        sampleRate: Int,
        tailPauseMs: Int,
        gen: Long,
    ) = withContext(Dispatchers.IO) {
        val hwMin = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufBytes = MobeiTtsEngine.computePcm16MonoBufferBytes(sampleRate, hwMin)
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufBytes)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        if (track.state != AudioTrack.STATE_INITIALIZED) {
            runCatching { track.release() }
            error("AudioTrack 初始化失败 (buf=$bufBytes, sr=$sampleRate)")
        }
        synchronized(trackLock) {
            if (gen != generation.get()) {
                runCatching { track.release() }
                return@withContext
            }
            activeTrack = track
        }

        try {
            track.play()
            var writtenFrames = 0
            var firstPacket = true
            for ((piece, gap) in channel) {
                if (!isActive || gen != generation.get()) return@withContext
                if (firstPacket) {
                    firstPacket = false
                    _state.value = _state.value.copy(isBuffering = false)
                }
                if (gap > 0) {
                    val silence = ShortArray(gap)
                    val sw = track.write(silence, 0, silence.size, AudioTrack.WRITE_BLOCKING)
                    if (sw > 0) writtenFrames += sw
                }
                var offset = 0
                while (offset < piece.size && isActive && gen == generation.get()) {
                    val count = minOf(2048, piece.size - offset)
                    val written = track.write(piece, offset, count, AudioTrack.WRITE_BLOCKING)
                    if (written <= 0) break
                    offset += written
                    writtenFrames += written
                }
            }
            if (writtenFrames > 0 && isActive && gen == generation.get()) {
                val tailSamples = ((sampleRate * tailPauseMs) / 1000).coerceAtLeast(256)
                val tailZero = ShortArray(tailSamples)
                val tw = runCatching { track.write(tailZero, 0, tailZero.size, AudioTrack.WRITE_BLOCKING) }.getOrDefault(0)
                if (tw > 0) writtenFrames += tw
                val deadline = System.currentTimeMillis() + tailPauseMs + 600L
                while (isActive && gen == generation.get() &&
                    runCatching { track.playbackHeadPosition }.getOrDefault(writtenFrames) < writtenFrames &&
                    System.currentTimeMillis() < deadline
                ) {
                    delay(15L)
                }
            }
        } finally {
            synchronized(trackLock) {
                if (activeTrack === track) activeTrack = null
            }
            runCatching { track.pause() }
            runCatching { track.flush() }
            runCatching { track.release() }
        }
    }

    fun stop() {
        generation.incrementAndGet()
        playJob?.cancel()
        playJob = null
        releaseTrack()
        _state.value = MobeiPlaybackState()
    }

    private fun releaseTrack() {
        val old = synchronized(trackLock) {
            val tmp = activeTrack
            activeTrack = null
            tmp
        }
        if (old != null) {
            runCatching { old.pause() }
            runCatching { old.flush() }
            runCatching { old.release() }
        }
    }
}
