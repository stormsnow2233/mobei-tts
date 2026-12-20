package com.storm.mobei.tts.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.runBlocking
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.tanh

/**
 * 漠北本地 ONNX 神经语音推理引擎（自研纯 Kotlin + ONNX Runtime，无 C++ sherpa-onnx 体积开销）：
 *
 * 相比通用推理封装的针对性优化：
 * 1. 按需从 `voices.bin` 随机读取单条 1KB 风格向量并做小容量 LRU 缓存，避免常驻 52MB 内存；
 * 2. 专为手机端中大核调优线程数 + `ALL_OPT` 图优化；
 * 3. 输出音频自动做直流偏置消除、轻度声线均衡（苏心轻语含 4.5 kHz 宽带缓坡高架空气感补偿）、
 *    C1 连续软膝限幅与 8 ms 淡入 + 24 ms 余弦淡出；
 * 4. 整段一次性合成路径（[synthesizePcm16]）额外经 [MobeiMastering] 做 ITU-R BS.1770 整段 LUFS 归一、
 *    限制器与 -60 dBFS 极轻粉红噪声底；流式路径保留逐块 RMS 响度平稳化；
 * 5. 苏心轻语默认旁路 TD-PSOLA 波形改调，按分句规划做局部数字加速、短句从容收尾（≤10 词 +0.04 length_scale）
 *    与超长无标点分句微停顿。
 */
class MobeiTtsEngine private constructor(
    private val modelDir: File,
    val architecture: ModelArchitecture,
    private val env: OrtEnvironment,
    private val primarySession: OrtSession,
    private val secondaryMaleFile: File?,
    private val threads: Int,
    private val lexicon: MobeiLexicon,
    private val maleLexicon: MobeiLexicon,
    val sampleRate: Int,
    val availableSpeakers: List<LocalSpeaker>,
    // Kokoro params
    private val kokoroSpeakerCount: Int,
    private val styleDim0: Int,
    private val styleDim2: Int,
    private val voicesFile: File?,
    // Piper params
    private val piperNoiseScale: Float,
    private val piperLengthScale: Float,
    private val piperNoiseW: Float,
    private val maleNoiseScale: Float,
    private val maleNoiseW: Float,
    private val primarySessionNumSpeakers: Int,
) : AutoCloseable {

    enum class ModelArchitecture { PIPER_VITS, KOKORO }

    private val maleSessionLock = Any()
    @Volatile
    private var secondaryMaleSession: OrtSession? = null
    @Volatile
    private var closed = false

    val numSpeakers: Int
        get() = availableSpeakers.size

    val isDualGenderCapable: Boolean
        get() = if (architecture == ModelArchitecture.KOKORO) {
            kokoroSpeakerCount >= 60
        } else {
            secondaryMaleFile != null
        }

    data class LocalSpeaker(
        val sid: Int,
        val code: String,
        val displayName: String,
        val desc: String,
        val isMale: Boolean,
    )

    data class PcmResult(
        val samples: ShortArray,
        val sampleRate: Int,
        val inferenceMs: Long,
    ) {
        val durationSec: Float
            get() = if (sampleRate > 0) samples.size.toFloat() / sampleRate.toFloat() else 0f
    }

    private val styleCacheLock = Any()
    private val styleCache = object : LinkedHashMap<Long, FloatArray>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, FloatArray>?): Boolean = size > 96
    }

    fun defaultFemaleSid(): Int =
        availableSpeakers.firstOrNull { !it.isMale }?.sid ?: availableSpeakers.firstOrNull()?.sid ?: 0

    fun defaultMaleSid(): Int =
        availableSpeakers.firstOrNull { it.isMale }?.sid ?: availableSpeakers.firstOrNull()?.sid ?: 0

    fun pickSpeakerForGender(narratorSid: Int, gender: String): Int {
        if (architecture == ModelArchitecture.KOKORO) {
            return pickKokoroSpeakerForGender(narratorSid, gender)
        }
        if (availableSpeakers.size <= 1) {
            return availableSpeakers.firstOrNull()?.sid ?: 0
        }
        return when (gender) {
            "M" -> defaultMaleSid()
            "F" -> defaultFemaleSid()
            else -> if (availableSpeakers.any { it.sid == narratorSid }) narratorSid else defaultFemaleSid()
        }
    }

    fun speakerDisplayName(sid: Int): String =
        availableSpeakers.firstOrNull { it.sid == sid }?.displayName ?: Companion.speakerDisplayName(sid)

    /**
     * 一次性合成整段文本并返回完整 PCM：
     * 先按分块合成、拼接（含自然停顿），最后做整段母带处理（LUFS 归一 + 软膝限幅 + 极轻粉红噪声底），
     * 保证块间响度一致、句间静音不产生"真空感"。Windows GUI 与 CLI 走此路径。
     */
    @JvmOverloads
    fun synthesizePcm16(
        text: String,
        sid: Int = defaultFemaleSid(),
        speed: Float = 1.0f,
        shouldContinue: () -> Boolean = { true },
    ): PcmResult {
        val t0 = System.nanoTime()
        val pieces = ArrayList<ShortArray>()
        val gaps = ArrayList<Int>()
        var totalSamples = 0
        runBlocking {
            synthesizeChunksStreaming(
                text = text,
                sid = sid,
                speed = speed,
                shouldContinue = shouldContinue,
                chunkLoudness = false,
            ) { piece, gapBefore ->
                pieces.add(piece)
                gaps.add(gapBefore)
                totalSamples += gapBefore + piece.size
            }
        }
        if (pieces.isEmpty()) {
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            return PcmResult(ShortArray(0), sampleRate, elapsedMs)
        }
        val combined = if (pieces.size == 1 && gaps[0] == 0) {
            pieces[0]
        } else {
            val buffer = ShortArray(totalSamples)
            var offset = 0
            for (i in pieces.indices) {
                offset += gaps[i]
                val piece = pieces[i]
                System.arraycopy(piece, 0, buffer, offset, piece.size)
                offset += piece.size
            }
            buffer
        }
        val mastered = MobeiMastering.masterWholeClip(combined, sampleRate)
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return PcmResult(mastered, sampleRate, elapsedMs)
    }

    /**
     * 流式合成接口（保留给 CLI 流式播放与 Android `MobeiAudioTrackPlayer` 首包即播）：
     * 逐块回调 PCM 与块前停顿；因无法预知整段响度，仍保留逐块 RMS 响度平稳化与逐块后处理。
     */
    suspend fun synthesizePcm16Streaming(
        text: String,
        sid: Int = defaultFemaleSid(),
        speed: Float = 1.0f,
        shouldContinue: () -> Boolean = { true },
        onChunkReady: suspend (samples: ShortArray, gapBeforeSamples: Int) -> Unit,
    ) {
        synthesizeChunksStreaming(
            text = text,
            sid = sid,
            speed = speed,
            shouldContinue = shouldContinue,
            chunkLoudness = true,
            onChunkReady = onChunkReady,
        )
    }

    private suspend fun synthesizeChunksStreaming(
        text: String,
        sid: Int,
        speed: Float,
        shouldContinue: () -> Boolean,
        chunkLoudness: Boolean,
        onChunkReady: suspend (samples: ShortArray, gapBeforeSamples: Int) -> Unit,
    ) {
        val safeSpeed = speed.coerceIn(0.5f, 2.5f)
        val maxTokens = if (architecture == ModelArchitecture.KOKORO) {
            (styleDim0 - 2).coerceIn(64, 480)
        } else {
            420
        }
        val speedDiv = safeSpeed.coerceIn(0.85f, 1.35f)
        val normalGapSamples = (sampleRate * (0.075f / speedDiv)).toInt() // 非苏心音色的子句间 75ms 自然换气停顿
        val stammerGapSamples = (sampleRate * (0.185f / speedDiv)).toInt() // 结巴停顿 185ms
        val hesitationGapSamples = (sampleRate * (0.255f / speedDiv)).toInt() // 省略号犹疑停顿 255ms
        var emittedAny = false
        var pendingGapKind = 0 // 0=normal, 1=stammer, 2=hesitation
        var pendingGapStyle: PhraseStyle? = null
        // 仅超长首句在首个较大意群逗号处提前首包；中短句整句一次推理保留跨逗号连贯语调
        val wholeTextPieces = splitPausePieces(text)
        val firstClauseMin = when {
            architecture != ModelArchitecture.PIPER_VITS -> 10
            wholeTextPieces.size == 1 && text.length > 34 -> 12
            else -> 20
        }
        val useMale = architecture == ModelArchitecture.PIPER_VITS && sid == PIPER_MALE_SID && secondaryMaleFile != null
        val activeLex = if (useMale) maleLexicon else lexicon
        val toneProfile = resolveToneProfile(sid)
        // 句读语气增强 / 韵律规划仅对苏心轻语极速女声启用，其余音色/架构保持原有行为
        val expressive = architecture == ModelArchitecture.PIPER_VITS && toneProfile == ToneProfile.SUXIN_SOFT_AIR
        val plannedUnits = if (expressive) {
            activeLex.planSpeechUnits(text)
        } else {
            listOf(PlannedSpeechUnit(text, 1.0f))
        }

        for ((uIdx, unit) in plannedUnits.withIndex()) {
            if (!shouldContinue()) return
            val pausePieces = splitPausePieces(unit.text)
            for ((pIdx, piecePair) in pausePieces.withIndex()) {
                if (!shouldContinue()) return
                val (pieceText, nextGapKind) = piecePair
                val chunks = activeLex.tokenizeToChunks(
                    rawText = pieceText,
                    maxInnerTokens = maxTokens,
                    firstClauseMinWords = if (uIdx == 0 && pIdx == 0) firstClauseMin else 20,
                )
                val pieceEllipsis = endsWithEllipsis(pieceText)
                for ((cIdx, chunk) in chunks.withIndex()) {
                    if (!shouldContinue()) return
                    val isLastOverall = uIdx == plannedUnits.lastIndex &&
                        pIdx == pausePieces.lastIndex &&
                        cIdx == chunks.lastIndex
                    val trailingEllipsis = cIdx == chunks.lastIndex && pieceEllipsis
                    val style = detectChunkStyle(chunk, trailingEllipsis, isLastOverall)
                    val chunkSpeed = if (expressive) {
                        (safeSpeed * style.speedFactor * unit.numberSpeedBoost).coerceIn(0.5f, 2.5f)
                    } else {
                        safeSpeed
                    }
                    val rawFloat = when (architecture) {
                        ModelArchitecture.KOKORO -> runKokoroChunk(
                            tokens = chunk,
                            sid = sid.coerceIn(0, (kokoroSpeakerCount - 1).coerceAtLeast(0)),
                            speed = safeSpeed,
                        )
                        ModelArchitecture.PIPER_VITS -> runPiperChunk(
                            tokens = chunk,
                            logicalSid = sid,
                            speed = chunkSpeed,
                            lengthScaleAdd = if (expressive) unit.shortSentenceLengthAdd else 0f,
                        )
                    }
                    if (rawFloat.isNotEmpty()) {
                        val processed = postProcessToPcm16(
                            raw = rawFloat,
                            sampleRate = sampleRate,
                            toneProfile = toneProfile,
                            phraseStyle = style,
                            chunkLoudness = chunkLoudness,
                        )
                        if (processed.isNotEmpty()) {
                            val prevStyle = pendingGapStyle
                            val gap = when {
                                !emittedAny -> 0
                                pendingGapKind == 2 -> hesitationGapSamples
                                pendingGapKind == 1 -> stammerGapSamples
                                expressive && prevStyle != null -> (sampleRate * (prevStyle.gapMs / 1000f / speedDiv)).toInt()
                                else -> normalGapSamples
                            }
                            pendingGapKind = 0
                            pendingGapStyle = style
                            emittedAny = true
                            onChunkReady(processed, gap)
                        }
                    }
                }
                if (pIdx < pausePieces.lastIndex && emittedAny && nextGapKind > 0) {
                    pendingGapKind = nextGapKind
                }
            }
        }
    }

    private fun resolveToneProfile(sid: Int): ToneProfile {
        if (architecture != ModelArchitecture.PIPER_VITS) return ToneProfile.NEUTRAL
        val speaker = availableSpeakers.firstOrNull { it.sid == sid }
        return when {
            speaker?.code?.contains("suxin", ignoreCase = true) == true -> ToneProfile.SUXIN_SOFT_AIR
            speaker?.isMale == true -> ToneProfile.MALE_BARITONE_SMOOTH
            else -> ToneProfile.PIPER_WARM_FEMALE
        }
    }

    private fun getOrLoadMaleSession(): OrtSession? {
        if (closed || secondaryMaleFile == null) return null
        secondaryMaleSession?.let { return it }
        synchronized(maleSessionLock) {
            if (closed) return null
            secondaryMaleSession?.let { return it }
            return createSessionWithFallback(env, secondaryMaleFile.absolutePath, threads).also {
                secondaryMaleSession = it
            }
        }
    }

    private fun runPiperChunk(tokens: LongArray, logicalSid: Int, speed: Float, lengthScaleAdd: Float = 0f): FloatArray {
        val maleSession = if (logicalSid == PIPER_MALE_SID) getOrLoadMaleSession() else null
        val useMaleSession = maleSession != null
        val activeSession = maleSession ?: primarySession
        val inputNames = activeSession.inputNames.toList()
        val xName = inputNames.firstOrNull { it == "input" || it == "x" } ?: inputNames.getOrElse(0) { "input" }
        val lenName = inputNames.firstOrNull { it.contains("length", true) } ?: inputNames.getOrElse(1) { "input_lengths" }
        val scalesName = inputNames.firstOrNull { it.contains("scale", true) } ?: inputNames.getOrElse(2) { "scales" }
        val sidName = inputNames.firstOrNull { it == "sid" }
        val langIdName = inputNames.firstOrNull { it == "langid" }

        val lengthScale = ((piperLengthScale + lengthScaleAdd) / speed).coerceIn(0.35f, 2.5f)
        val activeNoiseScale = if (useMaleSession) maleNoiseScale else piperNoiseScale
        val activeNoiseW = if (useMaleSession) maleNoiseW else piperNoiseW
        val scalesArr = floatArrayOf(activeNoiseScale, lengthScale, activeNoiseW)
        val lenArr = longArrayOf(tokens.size.toLong())
        val modelSid = if (!useMaleSession && primarySessionNumSpeakers > 1) {
            logicalSid.coerceIn(0, primarySessionNumSpeakers - 1).toLong()
        } else {
            0L
        }

        val tX = OnnxTensor.createTensor(env, LongBuffer.wrap(tokens), longArrayOf(1L, tokens.size.toLong()))
        val tLen = OnnxTensor.createTensor(env, LongBuffer.wrap(lenArr), longArrayOf(1L))
        val tScales = OnnxTensor.createTensor(env, FloatBuffer.wrap(scalesArr), longArrayOf(3L))
        var tSid: OnnxTensor? = null
        var tLang: OnnxTensor? = null
        try {
            val inputs = LinkedHashMap<String, OnnxTensor>(5)
            inputs[xName] = tX
            inputs[lenName] = tLen
            inputs[scalesName] = tScales
            if (sidName != null) {
                tSid = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(modelSid)), longArrayOf(1L))
                inputs[sidName] = tSid
            }
            if (langIdName != null) {
                tLang = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(0L)), longArrayOf(1L))
                inputs[langIdName] = tLang
            }
            activeSession.run(inputs).use { results ->
                val outTensor = results[0] as? OnnxTensor ?: return FloatArray(0)
                val fb = outTensor.floatBuffer ?: return FloatArray(0)
                val out = FloatArray(fb.remaining())
                fb.get(out)
                return out
            }
        } finally {
            runCatching { tX.close() }
            runCatching { tLen.close() }
            runCatching { tScales.close() }
            runCatching { tSid?.close() }
            runCatching { tLang?.close() }
        }
    }

    private fun runKokoroChunk(tokens: LongArray, sid: Int, speed: Float): FloatArray {
        val inputNames = primarySession.inputNames.toList()
        val tokenInputName = inputNames.firstOrNull { it.contains("token", true) || it == "x" }
            ?: inputNames.getOrElse(0) { "tokens" }
        val styleInputName = inputNames.firstOrNull { it.contains("style", true) }
            ?: inputNames.getOrElse(1) { "style" }
        val speedInputName = inputNames.firstOrNull { it.contains("speed", true) }
            ?: inputNames.getOrElse(2) { "speed" }

        val innerLen = (tokens.size - 2).coerceIn(0, styleDim0 - 1)
        val styleVec = loadStyleVector(sid, innerLen)
        val speedArr = floatArrayOf(speed)

        OnnxTensor.createTensor(env, LongBuffer.wrap(tokens), longArrayOf(1L, tokens.size.toLong())).use { tTokens ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(styleVec), longArrayOf(1L, styleDim2.toLong())).use { tStyle ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(speedArr), longArrayOf(1L)).use { tSpeed ->
                    val inputs = mapOf(
                        tokenInputName to tTokens,
                        styleInputName to tStyle,
                        speedInputName to tSpeed,
                    )
                    primarySession.run(inputs).use { results ->
                        val outTensor = results[0] as? OnnxTensor ?: return FloatArray(0)
                        val fb = outTensor.floatBuffer ?: return FloatArray(0)
                        val out = FloatArray(fb.remaining())
                        fb.get(out)
                        return out
                    }
                }
            }
        }
    }

    private fun loadStyleVector(sid: Int, innerLen: Int): FloatArray {
        val file = voicesFile ?: error("voices.bin 不存在")
        val cacheKey = (sid.toLong() shl 20) or innerLen.toLong()
        synchronized(styleCacheLock) {
            styleCache[cacheKey]?.let { return it }
        }

        val floatOffset = (sid.toLong() * styleDim0.toLong() + innerLen.toLong()) * styleDim2.toLong()
        val byteOffset = floatOffset * 4L
        val rawBytes = ByteArray(styleDim2 * 4)
        RandomAccessFile(file, "r").use { raf ->
            if (byteOffset + rawBytes.size <= raf.length()) {
                raf.seek(byteOffset)
                raf.readFully(rawBytes)
            }
        }
        val fb = ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val vec = FloatArray(styleDim2)
        fb.get(vec)

        synchronized(styleCacheLock) {
            styleCache[cacheKey] = vec
        }
        return vec
    }

    override fun close() {
        closed = true
        runCatching { primarySession.close() }
        synchronized(maleSessionLock) {
            runCatching { secondaryMaleSession?.close() }
            secondaryMaleSession = null
        }
    }

    companion object {
        const val PIPER_FEMALE_SID = 0
        const val PIPER_MALE_SID = 1

        /** 苏心轻语推理参数：平衡声调稳定性与自然气声，避免 noise_scale 过低发干发哑。 */
        const val SUXIN_NOISE_SCALE = 0.55f
        const val SUXIN_LENGTH_SCALE = 1.04f
        const val SUXIN_NOISE_W = 0.72f

        /** 苏心轻语高频"空气感"补偿：温和抬升 +1.2 dB，保留通透度同时避免放大 int8 高频颗粒导致沙哑。 */
        const val SUXIN_AIR_SHELF_HZ = 4800.0
        const val SUXIN_AIR_SHELF_DB = 1.2
        const val SUXIN_AIR_SHELF_SLOPE = 0.55

        /** 分块首尾处理：首部保留 45 ms 自然起音包络；尾部保留 28 ms 并以 24 ms 余弦淡出，完整保留末字自然气声衰减。 */
        internal const val CHUNK_ONSET_PAD_SEC = 0.045f
        internal const val CHUNK_TAIL_PAD_SEC = 0.028f
        internal const val CHUNK_FADE_IN_SEC = 0.008f
        internal const val CHUNK_FADE_OUT_SEC = 0.024f

        const val DEFAULT_FEMALE_SID = 3  // Kokoro zf_001
        const val DEFAULT_FEMALE_DIALOG_SID = 14 // Kokoro zf_021
        const val DEFAULT_MALE_SID = 58   // Kokoro zm_009

        private val STAMMER_SPLIT_REGEX = Regex("""([\u4E00-\u9FFF]{1,2})[、,，]+(?=\1)""")
        private val INTERNAL_ELLIPSIS_REGEX = Regex("""(?:…{1,}|(?<!\d)\.{3,})(?=\s*[\u4E00-\u9FFF]{2,})""")

        internal enum class ToneProfile {
            NEUTRAL,
            SUXIN_SOFT_AIR,
            PIPER_WARM_FEMALE,
            MALE_BARITONE_SMOOTH,
        }

        internal fun splitStammerPieces(text: String): List<String> {
            val matches = STAMMER_SPLIT_REGEX.findAll(text).toList()
            if (matches.isEmpty()) return listOf(text)
            val out = ArrayList<String>(matches.size + 1)
            var cursor = 0
            for (m in matches) {
                val headWithComma = text.substring(cursor, m.range.first) + m.groupValues[1] + ","
                if (headWithComma.any { MobeiTextNormalizer.isCjk(it) || it.isLetterOrDigit() }) {
                    out.add(headWithComma)
                }
                cursor = m.range.last + 1
            }
            val tail = text.substring(cursor)
            if (tail.isNotBlank()) out.add(tail)
            return out.ifEmpty { listOf(text) }
        }

        internal fun splitPausePieces(text: String): List<Pair<String, Int>> {
            val stammers = splitStammerPieces(text)
            val out = ArrayList<Pair<String, Int>>(stammers.size + 2)
            for ((sIdx, piece) in stammers.withIndex()) {
                val hasNextStammer = sIdx < stammers.lastIndex
                val ellipses = INTERNAL_ELLIPSIS_REGEX.findAll(piece).toList()
                if (ellipses.isEmpty()) {
                    out.add(piece to if (hasNextStammer) 1 else 0)
                    continue
                }
                var cursor = 0
                for (m in ellipses) {
                    val leftRaw = piece.substring(cursor, m.range.first).trim()
                    if (leftRaw.any { MobeiTextNormalizer.isCjk(it) || it.isLetterOrDigit() }) {
                        val lc = leftRaw.lastOrNull()
                        val withComma = if (lc != null && lc in charArrayOf(',', '，', '、', '.', '。', '!', '！', '?', '？')) {
                            leftRaw
                        } else {
                            "$leftRaw,"
                        }
                        out.add(withComma to 2)
                    }
                    cursor = m.range.last + 1
                }
                val tail = piece.substring(cursor).trim()
                if (tail.isNotBlank()) {
                    out.add(tail to if (hasNextStammer) 1 else 0)
                }
            }
            return out.ifEmpty { listOf(text to 0) }
        }

        val CURATED_SPEAKERS = listOf(
            LocalSpeaker(3, "zf_001", "清荷女声 001", "清晰自然耐听，适合小说旁白", isMale = false),
            LocalSpeaker(14, "zf_021", "温婉女声 021", "温柔柔润，适合言情女生对白", isMale = false),
            LocalSpeaker(22, "zf_036", "明朗女声 036", "清脆有活力，适合轻小说对话", isMale = false),
            LocalSpeaker(37, "zf_070", "知性女声 070", "声线沉稳自然，适合长篇连听", isMale = false),
            LocalSpeaker(58, "zm_009", "朗润男声 009", "清朗流畅，适合青年男主声线", isMale = true),
            LocalSpeaker(60, "zm_011", "沉稳男声 011", "低沉稳健，适合玄幻悬疑叙事", isMale = true),
            LocalSpeaker(77, "zm_050", "播音男声 050", "吐字饱满扎实，适合旁白播音", isMale = true),
            LocalSpeaker(102, "zm_100", "磁性男声 100", "厚实有质感，适合深沉角色", isMale = true),
        )

        val SUXIN_SPEAKER = LocalSpeaker(
            PIPER_FEMALE_SID,
            "zh_en-suxin-light",
            "苏心轻语 极速",
            "CosyVoice3 蒸馏极速女声",
            isMale = false,
        )

        val PIPER_DUAL_SPEAKERS = listOf(
            LocalSpeaker(PIPER_FEMALE_SID, "zh_CN-xiao_ya", "小雅女声 轻亮", "本地高响应女声，适合小说旁白", isMale = false),
            LocalSpeaker(PIPER_MALE_SID, "zh_CN-chaowen", "超文男声 朗润", "本地高响应男声，适合男生对白", isMale = true),
        )

        fun pickSpeakerForGender(narratorSid: Int, gender: String): Int =
            pickKokoroSpeakerForGender(narratorSid, gender)

        private fun pickKokoroSpeakerForGender(narratorSid: Int, gender: String): Int {
            val isNarratorMale = narratorSid in 58..102
            return when (gender) {
                "M" -> if (isNarratorMale) narratorSid else DEFAULT_MALE_SID
                "F" -> when {
                    isNarratorMale -> DEFAULT_FEMALE_SID
                    narratorSid == DEFAULT_FEMALE_SID -> DEFAULT_FEMALE_DIALOG_SID
                    else -> narratorSid
                }
                else -> narratorSid
            }
        }

        fun speakerDisplayName(sid: Int): String =
            CURATED_SPEAKERS.firstOrNull { it.sid == sid }?.displayName
                ?: PIPER_DUAL_SPEAKERS.firstOrNull { it.sid == sid }?.displayName
                ?: "离线音色 #$sid"

        internal fun optimizedCacheFileFor(modelPath: String): File? {
            val src = File(modelPath)
            val parent = src.parentFile ?: return null
            if (!src.isFile || src.length() <= 0L) return null
            val cacheDir = File(parent, ".mobei_cache")
            return File(cacheDir, "${src.name}_${src.length()}_${src.lastModified()}.opt.onnx")
        }

        private fun cleanupStaleOptCaches(src: File, keep: File) {
            val prefix = "${src.name}_"
            keep.parentFile?.listFiles()?.forEach { f ->
                if (f != keep && f.name.startsWith(prefix)) {
                    runCatching { f.delete() }
                }
            }
        }

        internal fun createSessionWithOptLevel(
            env: OrtEnvironment,
            modelPath: String,
            threads: Int,
            optLevel: OrtSession.SessionOptions.OptLevel,
            optimizedModelOutputPath: String? = null,
        ): OrtSession {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads.coerceIn(1, 6))
                setInterOpNumThreads(1)
                setOptimizationLevel(optLevel)
                if (!optimizedModelOutputPath.isNullOrBlank()) {
                    setOptimizedModelFilePath(optimizedModelOutputPath)
                }
            }
            return try {
                env.createSession(modelPath, opts)
            } finally {
                opts.close()
            }
        }

        internal fun createSessionWithFallback(
            env: OrtEnvironment,
            modelPath: String,
            threads: Int,
        ): OrtSession {
            val srcFile = File(modelPath)
            val cacheFile = optimizedCacheFileFor(modelPath)

            // 1. 热启动快路径：命中 .mobei_cache/*.opt.onnx 时直接 NO_OPT 加载，跳过全部图重写与常量折叠
            if (cacheFile != null && cacheFile.isFile && cacheFile.length() > 1024L) {
                try {
                    return createSessionWithOptLevel(
                        env = env,
                        modelPath = cacheFile.absolutePath,
                        threads = threads,
                        optLevel = OrtSession.SessionOptions.OptLevel.NO_OPT,
                    )
                } catch (_: OrtException) {
                    runCatching { cacheFile.delete() }
                }
            }

            // 2. 冷启动路径：首次做 EXTENDED_OPT（失败降级 BASIC_OPT）并将优化图原子落盘到 .mobei_cache/*.opt.onnx
            cacheFile?.parentFile?.mkdirs()
            val tmpCache = cacheFile?.let { File(it.parentFile, "${it.nameWithoutExtension}.tmp.onnx") }
            tmpCache?.let { runCatching { it.delete() } }

            val session = try {
                createSessionWithOptLevel(
                    env = env,
                    modelPath = modelPath,
                    threads = threads,
                    optLevel = OrtSession.SessionOptions.OptLevel.EXTENDED_OPT,
                    optimizedModelOutputPath = tmpCache?.absolutePath,
                )
            } catch (_: OrtException) {
                tmpCache?.let { runCatching { it.delete() } }
                createSessionWithOptLevel(
                    env = env,
                    modelPath = modelPath,
                    threads = threads,
                    optLevel = OrtSession.SessionOptions.OptLevel.BASIC_OPT,
                    optimizedModelOutputPath = tmpCache?.absolutePath,
                )
            }

            if (cacheFile != null && tmpCache != null && tmpCache.isFile && tmpCache.length() > 1024L) {
                runCatching {
                    if (cacheFile.exists()) cacheFile.delete()
                    if (tmpCache.renameTo(cacheFile)) {
                        cleanupStaleOptCaches(srcFile, cacheFile)
                    } else {
                        tmpCache.delete()
                    }
                }
            }
            return session
        }

        private fun <T> awaitFuture(future: java.util.concurrent.CompletableFuture<T>): T = try {
            future.get()
        } catch (e: java.util.concurrent.ExecutionException) {
            throw e.cause ?: e
        }

        @JvmStatic
        @JvmOverloads
        fun open(modelDir: File, threads: Int = recommendedThreads()): MobeiTtsEngine {
            val voicesFile = File(modelDir, "voices.bin")
            val tokensFile = File(modelDir, "tokens.txt")

            val env = OrtEnvironment.getEnvironment()

            return if (voicesFile.exists()) {
                require(tokensFile.exists()) { "缺少音素表 tokens.txt" }
                val modelFile = resolveKokoroModelFile(modelDir)
                val zhLexiconFile = File(modelDir, "lexicon-zh.txt")
                val enLexiconFile = File(modelDir, "lexicon-us-en.txt").takeIf { it.exists() }
                require(modelFile.exists()) { "缺少 Kokoro ONNX 模型文件" }
                require(zhLexiconFile.exists()) { "缺少中文词典 lexicon-zh.txt" }

                // 词典加载与 ONNX Session 初始化互不依赖，双线程并行隐藏词典加载耗时
                val lexiconFuture = java.util.concurrent.CompletableFuture.supplyAsync {
                    MobeiLexicon.load(tokensFile, zhLexiconFile, enLexiconFile, isPiper = false)
                }
                val session = try {
                    createSessionWithFallback(env, modelFile.absolutePath, threads)
                } catch (t: Throwable) {
                    lexiconFuture.cancel(true)
                    throw t
                }
                val lexicon = try {
                    awaitFuture(lexiconFuture)
                } catch (t: Throwable) {
                    runCatching { session.close() }
                    throw t
                }

                val meta = session.metadata.customMetadata
                val sampleRate = meta["sample_rate"]?.toIntOrNull() ?: 24000
                val numSpeakers = meta["n_speakers"]?.toIntOrNull() ?: 103
                val styleDims = (meta["style_dim"] ?: "510,1,256")
                    .split(',')
                    .mapNotNull { it.trim().toIntOrNull() }
                val styleDim0 = styleDims.getOrElse(0) { 510 }
                val styleDim2 = styleDims.getOrElse(2) { 256 }

                MobeiTtsEngine(
                    modelDir = modelDir,
                    architecture = ModelArchitecture.KOKORO,
                    env = env,
                    primarySession = session,
                    secondaryMaleFile = null,
                    threads = threads,
                    lexicon = lexicon,
                    maleLexicon = lexicon,
                    sampleRate = sampleRate,
                    availableSpeakers = CURATED_SPEAKERS,
                    kokoroSpeakerCount = numSpeakers,
                    styleDim0 = styleDim0,
                    styleDim2 = styleDim2,
                    voicesFile = voicesFile,
                    piperNoiseScale = 0f,
                    piperLengthScale = 1f,
                    piperNoiseW = 0f,
                    maleNoiseScale = 0f,
                    maleNoiseW = 0f,
                    primarySessionNumSpeakers = numSpeakers,
                )
            } else {
                val onnxFiles = modelDir.listFiles { f ->
                    f.isFile && f.name.endsWith(".onnx", ignoreCase = true) && !f.name.startsWith(".mobei_")
                }?.sortedBy { it.name }.orEmpty()
                require(onnxFiles.isNotEmpty()) { "缺少 Piper ONNX 模型文件" }

                val suxinFile = onnxFiles.firstOrNull { it.name.contains("suxin", true) }
                val femaleFile = suxinFile ?: onnxFiles.firstOrNull {
                    it.name.contains("xiao_ya", true) || it.name.contains("female", true) || it.name.contains("huayan", true)
                }
                val maleFile = onnxFiles.firstOrNull {
                    it.name.contains("chaowen", true) || it.name.contains("male", true)
                }

                val primaryFile = femaleFile ?: maleFile ?: onnxFiles.first()
                val secondaryFile = if (femaleFile != null && maleFile != null && maleFile != primaryFile) {
                    maleFile
                } else {
                    null
                }
                val isPrimarySuxin = primaryFile.name.contains("suxin", true)
                val isMaleSuxin = secondaryFile?.name?.contains("suxin", true) == true

                if (isPrimarySuxin && (!tokensFile.exists() || tokensFile.length() < 1200L)) {
                    val suxinJson = File(modelDir, "${primaryFile.name}.json")
                    val generated = MobeiLexicon.parseTokensFromPiperJson(suxinJson)
                    if (generated != null) {
                        tokensFile.writeText(generated, Charsets.UTF_8)
                    }
                }
                require(tokensFile.exists()) { "缺少音素表 tokens.txt" }

                val lexiconFile = File(modelDir, "lexicon.txt")
                require(lexiconFile.exists()) { "缺少中文词典 lexicon.txt" }

                // 词典加载与 ONNX Session 初始化并行执行
                val lexiconFuture = java.util.concurrent.CompletableFuture.supplyAsync {
                    MobeiLexicon.load(
                        tokensFile = tokensFile,
                        zhLexiconFile = lexiconFile,
                        enLexiconFile = null,
                        isPiper = true,
                        groupPadZero = isPrimarySuxin,
                    )
                }
                val primarySession = try {
                    createSessionWithFallback(env, primaryFile.absolutePath, threads)
                } catch (t: Throwable) {
                    lexiconFuture.cancel(true)
                    throw t
                }
                val lexicon = try {
                    awaitFuture(lexiconFuture)
                } catch (t: Throwable) {
                    runCatching { primarySession.close() }
                    throw t
                }
                val maleLexicon = lexicon.withGroupPadZero(isMaleSuxin)

                val meta = primarySession.metadata.customMetadata
                val sampleRate = meta["sample_rate"]?.toIntOrNull() ?: 22050
                val nSpeakersMeta = meta["n_speakers"]?.toIntOrNull() ?: 1
                val metaNoiseScale = meta["noise_scale"]?.toFloatOrNull() ?: 0.667f
                val metaNoiseW = meta["noise_w"]?.toFloatOrNull() ?: 0.8f
                // 苏心轻语采用风格网格实测选定的参数（noise_scale 0.60 / noise_w 0.80 / length_scale 1.04：
                // 句间停顿与字音更从容，同时保持自然语调起伏）；其余 Piper 模型仍按原规则压低随机性
                val noiseScale = if (isPrimarySuxin) SUXIN_NOISE_SCALE else metaNoiseScale.coerceAtMost(0.50f)
                val lengthScale = if (isPrimarySuxin) SUXIN_LENGTH_SCALE else (meta["length_scale"]?.toFloatOrNull() ?: 1.0f)
                val noiseW = if (isPrimarySuxin) SUXIN_NOISE_W else metaNoiseW.coerceAtMost(0.62f)
                val maleNoiseScale = if (isMaleSuxin) metaNoiseScale else 0.48f
                val maleNoiseW = if (isMaleSuxin) metaNoiseW else 0.60f

                val speakers = when {
                    secondaryFile != null && isPrimarySuxin -> listOf(
                        SUXIN_SPEAKER,
                        PIPER_DUAL_SPEAKERS[1],
                    )
                    secondaryFile != null -> PIPER_DUAL_SPEAKERS
                    isPrimarySuxin -> listOf(SUXIN_SPEAKER)
                    maleFile == primaryFile -> listOf(
                        LocalSpeaker(0, "zh_CN-chaowen", "超文男声 朗润", "本地高响应男声，适合小说朗读", isMale = true)
                    )
                    else -> listOf(
                        LocalSpeaker(0, "zh_CN-xiao_ya", "小雅女声 轻亮", "本地高响应女声，适合小说朗读", isMale = false)
                    )
                }

                MobeiTtsEngine(
                    modelDir = modelDir,
                    architecture = ModelArchitecture.PIPER_VITS,
                    env = env,
                    primarySession = primarySession,
                    secondaryMaleFile = secondaryFile,
                    threads = threads,
                    lexicon = lexicon,
                    maleLexicon = maleLexicon,
                    sampleRate = sampleRate,
                    availableSpeakers = speakers,
                    kokoroSpeakerCount = 0,
                    styleDim0 = 0,
                    styleDim2 = 0,
                    voicesFile = null,
                    piperNoiseScale = noiseScale,
                    piperLengthScale = lengthScale,
                    piperNoiseW = noiseW,
                    maleNoiseScale = maleNoiseScale,
                    maleNoiseW = maleNoiseW,
                    primarySessionNumSpeakers = nSpeakersMeta,
                )
            }
        }

        private fun resolveKokoroModelFile(dir: File): File {
            val int8 = File(dir, "model.int8.onnx")
            if (int8.exists()) return int8
            return File(dir, "model.onnx")
        }

        @JvmStatic
        fun expressiveSpeed(baseSpeed: Float, segment: DialogueSegment): Float {
            val safeBase = baseSpeed.coerceIn(0.5f, 2.5f)
            val trimmed = segment.text.trimEnd('”', '」', '』', '"', '’', '）', ')', ' ', '\t')
            val factor = when {
                trimmed.endsWith("……") || trimmed.endsWith("...") || trimmed.endsWith("——") -> 0.95f
                (trimmed.endsWith("！") || trimmed.endsWith("!")) && trimmed.length <= 26 -> 1.03f
                (trimmed.endsWith("？") || trimmed.endsWith("?")) && trimmed.length <= 28 -> 1.015f
                else -> 1.0f
            }
            return (safeBase * factor).coerceIn(0.5f, 2.5f)
        }

        @JvmStatic
        @JvmOverloads
        fun recommendedPauseMs(curr: DialogueSegment, next: DialogueSegment? = null, baseSpeed: Float = 1.0f): Int {
            val trimmed = curr.text.trimEnd('”', '」', '』', '"', '’', '）', ')', ' ', '\t')
            var pauseMs = when {
                trimmed.endsWith("……") || trimmed.endsWith("...") || trimmed.endsWith("——") -> 300
                trimmed.endsWith("！") || trimmed.endsWith("!") || trimmed.endsWith("？") || trimmed.endsWith("?") -> 220
                trimmed.endsWith("。") || trimmed.endsWith(".") || trimmed.endsWith("；") || trimmed.endsWith(";") -> 165
                else -> 95
            }
            if (curr.isParagraphEnd) {
                pauseMs = maxOf(pauseMs + 110, 340)
            }
            if (next != null && next.gender != curr.gender) {
                pauseMs = maxOf(pauseMs, 280)
            }
            val scale = 1.0f / baseSpeed.coerceIn(0.75f, 1.55f)
            return (pauseMs * scale).toInt().coerceIn(70, 480)
        }

        @JvmStatic
        fun recommendedThreads(): Int {
            val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
            return minOf(4, maxOf(2, cores / 2))
        }

        internal fun postProcessToPcm16(raw: FloatArray, sampleRate: Int): ShortArray =
            postProcessToPcm16(raw, sampleRate, ToneProfile.NEUTRAL, PhraseStyle.STATEMENT)

        internal fun postProcessToPcm16(
            raw: FloatArray,
            sampleRate: Int,
            toneProfile: ToneProfile,
        ): ShortArray = postProcessToPcm16(raw, sampleRate, toneProfile, PhraseStyle.STATEMENT)

        internal fun postProcessToPcm16(
            raw: FloatArray,
            sampleRate: Int,
            toneProfile: ToneProfile,
            phraseStyle: PhraseStyle,
            chunkLoudness: Boolean = false,
        ): ShortArray {
            if (raw.isEmpty()) return ShortArray(0)
            var peak = 0f
            for (s in raw) {
                val av = abs(s)
                if (av > peak) peak = av
            }
            if (peak < 1e-6f) return ShortArray(0)

            // 1. 相对+底噪双重阈值裁剪首尾空白：首部保留 45 ms 自然起音包络（防削掉轻辅音），
            //    尾部仅保留 15 ms 并以 24 ms 余弦淡出覆盖末字衰减段，避免收尾硬切感
            val threshold = maxOf(peak * 0.004f, 0.0008f)
            val onsetPad = (sampleRate * CHUNK_ONSET_PAD_SEC).toInt()
            val tailPad = (sampleRate * CHUNK_TAIL_PAD_SEC).toInt()
            var start = 0
            while (start < raw.size && abs(raw[start]) < threshold) start++
            var end = raw.size - 1
            while (end > start && abs(raw[end]) < threshold) end--

            if (start >= end) return ShortArray(0)
            val sIdx = (start - onsetPad).coerceAtLeast(0)
            val eIdx = (end + tailPad).coerceAtMost(raw.size - 1)
            val len = eIdx - sIdx + 1

            // 2. 直流偏置消除并拷入连续工作缓冲
            var sum = 0.0
            for (i in sIdx..eIdx) sum += raw[i]
            val mean = (sum / len).toFloat()
            var work = FloatArray(len)
            for (i in 0 until len) {
                work[i] = raw[sIdx + i] - mean
            }

            // 3. 轻度人声暖声平衡（柔和去金属高刺音 + 为薄亮音色补充低频胸腔感）
            when (toneProfile) {
                ToneProfile.PIPER_WARM_FEMALE -> {
                    applyShelfBiquad(work, sampleRate, freqHz = 250.0, gainDb = 2.2, highShelf = false)
                    applyShelfBiquad(work, sampleRate, freqHz = 4900.0, gainDb = -2.5, highShelf = true)
                }
                ToneProfile.MALE_BARITONE_SMOOTH -> {
                    applyShelfBiquad(work, sampleRate, freqHz = 5200.0, gainDb = -1.8, highShelf = true)
                }
                // 苏心轻语：实测 2.5–4.5 kHz 无窄带共振（3.75–4.6 kHz 反为低谷），不加窄 Q 钟形滤波；
                // 改为一条宽带缓坡高架补充 4.5 kHz 以上空气感/齿音通透度，抵消模型自身的偏暗滚降
                ToneProfile.SUXIN_SOFT_AIR -> {
                    applyShelfBiquad(
                        samples = work,
                        sampleRate = sampleRate,
                        freqHz = SUXIN_AIR_SHELF_HZ,
                        gainDb = SUXIN_AIR_SHELF_DB,
                        highShelf = true,
                        slope = SUXIN_AIR_SHELF_SLOPE,
                    )
                }
                ToneProfile.NEUTRAL -> Unit
            }

            // 3b. 句末语调轮廓塑形（默认旁路 TD-PSOLA 波形改调：实测会引入颗粒感/失真，
            // 语调起伏交还 VITS 原生 length_scale 与标点停顿；仅 -Dmobei.prosody.psola=true 时启用做 A/B）
            if (toneProfile == ToneProfile.SUXIN_SOFT_AIR &&
                System.getProperty("mobei.prosody.psola", "false").toBoolean()
            ) {
                val shaped = runCatching { ProsodyShaper.shape(work, sampleRate, phraseStyle) }.getOrNull()
                if (shaped != null && shaped.size == work.size) {
                    work = shaped
                }
            }

            // 4. 逐块轻度响度均衡（仅流式路径启用；整段一次性合成由 MobeiMastering 做整段 LUFS 归一）
            var baseGain = 1.0f
            if (chunkLoudness) {
                var sqSum = 0.0
                for (v in work) sqSum += v * v
                val rms = kotlin.math.sqrt(sqSum / len).toFloat()
                baseGain = if (len >= (sampleRate * 0.18f).toInt() && rms > 0.014f) {
                    (0.105f / rms).coerceIn(0.78f, 1.55f)
                } else {
                    1.0f
                }
            }
            // 感叹句额外抬升 10% 局部响度，形成语气对比（整段母带/限幅器兜底防削波）
            val gain = baseGain * phraseStyle.gainFactor

            // 5. C1 连续软膝限幅器（消除旧版 0.92->tanh 的 21% 阶跃突变）+ 8ms 淡入 + 24ms 余弦淡出
            val knee = 0.84f
            val headroom = 0.145f // 上限渐近 0.985f，在 x=0.84 处值和一阶导数完全连续
            val fadeInSamples = minOf((sampleRate * CHUNK_FADE_IN_SEC).toInt().coerceAtLeast(1), len / 2)
            val fadeOutSamples = minOf((sampleRate * CHUNK_FADE_OUT_SEC).toInt().coerceAtLeast(1), len / 2)
            val out = ShortArray(len)
            for (i in 0 until len) {
                var v = work[i] * gain
                val av = abs(v)
                if (av > knee) {
                    val soft = knee + headroom * tanh(((av - knee) / headroom).toDouble()).toFloat()
                    v = if (v >= 0f) soft else -soft
                }
                if (i < fadeInSamples) {
                    val t = i.toDouble() / fadeInSamples.toDouble()
                    v *= (0.5 * (1.0 - kotlin.math.cos(kotlin.math.PI * t))).toFloat()
                } else if (i >= len - fadeOutSamples) {
                    val t = (len - 1 - i).toDouble() / fadeOutSamples.toDouble()
                    v *= (0.5 * (1.0 - kotlin.math.cos(kotlin.math.PI * t))).toFloat()
                }
                val scaled = (v * 32767f).roundToInt().coerceIn(-32768, 32767)
                out[i] = scaled.toShort()
            }
            return out
        }

        private fun applyShelfBiquad(
            samples: FloatArray,
            sampleRate: Int,
            freqHz: Double,
            gainDb: Double,
            highShelf: Boolean,
            slope: Double = 0.72,
        ) {
            if (samples.isEmpty() || sampleRate <= 0) return
            val clampedFc = freqHz.coerceIn(60.0, sampleRate * 0.45)
            val a = Math.pow(10.0, gainDb / 40.0)
            val w0 = 2.0 * kotlin.math.PI * clampedFc / sampleRate
            val cosW = kotlin.math.cos(w0)
            val sinW = kotlin.math.sin(w0)
            val alpha = sinW / 2.0 * kotlin.math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
            val twoSqrtAAlpha = 2.0 * kotlin.math.sqrt(a) * alpha

            val a0: Double
            val b0: Double
            val b1: Double
            val b2: Double
            val a1: Double
            val a2: Double
            if (highShelf) {
                a0 = (a + 1.0) - (a - 1.0) * cosW + twoSqrtAAlpha
                b0 = a * ((a + 1.0) + (a - 1.0) * cosW + twoSqrtAAlpha) / a0
                b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cosW) / a0
                b2 = a * ((a + 1.0) + (a - 1.0) * cosW - twoSqrtAAlpha) / a0
                a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cosW) / a0
                a2 = ((a + 1.0) - (a - 1.0) * cosW - twoSqrtAAlpha) / a0
            } else {
                a0 = (a + 1.0) + (a - 1.0) * cosW + twoSqrtAAlpha
                b0 = a * ((a + 1.0) - (a - 1.0) * cosW + twoSqrtAAlpha) / a0
                b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cosW) / a0
                b2 = a * ((a + 1.0) - (a - 1.0) * cosW - twoSqrtAAlpha) / a0
                a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cosW) / a0
                a2 = ((a + 1.0) + (a - 1.0) * cosW - twoSqrtAAlpha) / a0
            }

            var z1 = 0.0
            var z2 = 0.0
            for (i in samples.indices) {
                val x = samples[i].toDouble()
                val y = b0 * x + z1
                z1 = b1 * x - a1 * y + z2
                z2 = b2 * x - a2 * y
                samples[i] = y.toFloat()
            }
        }

        @JvmStatic
        fun encodeWavBytes(pcm: ShortArray, sampleRate: Int): ByteArray {
            val dataLen = pcm.size * 2
            val out = ByteArrayOutputStream(44 + dataLen)
            val hdr = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            hdr.put("RIFF".toByteArray(Charsets.US_ASCII))
            hdr.putInt(36 + dataLen)
            hdr.put("WAVE".toByteArray(Charsets.US_ASCII))
            hdr.put("fmt ".toByteArray(Charsets.US_ASCII))
            hdr.putInt(16) // PCM chunk size
            hdr.putShort(1) // PCM format
            hdr.putShort(1) // Mono
            hdr.putInt(sampleRate)
            hdr.putInt(sampleRate * 2) // ByteRate
            hdr.putShort(2) // BlockAlign
            hdr.putShort(16) // BitsPerSample
            hdr.put("data".toByteArray(Charsets.US_ASCII))
            hdr.putInt(dataLen)
            out.write(hdr.array())

            val pcmBuf = ByteBuffer.allocate(dataLen).order(ByteOrder.LITTLE_ENDIAN)
            for (s in pcm) pcmBuf.putShort(s)
            out.write(pcmBuf.array())
            return out.toByteArray()
        }

        @JvmStatic
        fun computePcm16MonoBufferBytes(sampleRate: Int, hwMinBytes: Int): Int {
            val safeRate = sampleRate.coerceAtLeast(8000)
            // 16-bit mono PCM 每帧 2 字节，至少保证 0.5 秒缓冲（= safeRate 字节），并严格按 4 字节边界向上对齐，避免 22050/2=11025 奇数引发 Invalid audio buffer size
            val minHalfSecBytes = safeRate
            val base = if (hwMinBytes > 0) maxOf(hwMinBytes, minHalfSecBytes) else minHalfSecBytes
            return (base + 3) and 3.inv()
        }
    }
}
