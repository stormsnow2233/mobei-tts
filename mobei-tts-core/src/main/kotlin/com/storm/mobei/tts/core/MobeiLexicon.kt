package com.storm.mobei.tts.core

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.Normalizer

/**
 * 韵律规划后的单个推理单元：原文片段 + 仅作用于该单元的局部语速放大系数（1.0 表示不加速），
 * 以及短句收尾从容度所需的额外 `length_scale`（0 表示不追加）。
 */
internal data class PlannedSpeechUnit(
    val text: String,
    val numberSpeedBoost: Float = 1.0f,
    val shortSentenceLengthAdd: Float = 0f,
)

/**
 * 漠北本地 TTS 词典与音素分词器：
 * - 解析 Kokoro `tokens.txt`（严格保留空格 Token ` 16` 等单字符符号）
 * - 解析 `lexicon-zh.txt`（含多字连读变调词库）与 `lexicon-us-en.txt` 直接存为紧凑 `IntArray`
 * - 支持中文最长词前向匹配（MaxPhraseLen）+ 英文分词与连字符拆分 + 长超限按停顿符安全分段
 */
class MobeiLexicon private constructor(
    private val tokenStr2Id: Map<String, Int>,
    private val lexicon: Map<String, IntArray>,
    private val maxPhraseLen: Int,
    private val breakTokenIds: Set<Int>,
    private val isPiper: Boolean,
    private val bosId: Long,
    private val eosId: Long,
    private val emitSpaceToken: Boolean,
    private val groupPadZero: Boolean,
) {
    private val hasEnglishIpa: Boolean =
        isPiper && tokenStr2Id.containsKey("ˈ") && tokenStr2Id.containsKey("ɪ")

    fun withGroupPadZero(enabled: Boolean): MobeiLexicon =
        if (enabled == groupPadZero) {
            this
        } else {
            MobeiLexicon(
                tokenStr2Id = tokenStr2Id,
                lexicon = lexicon,
                maxPhraseLen = maxPhraseLen,
                breakTokenIds = breakTokenIds,
                isPiper = isPiper,
                bosId = bosId,
                eosId = eosId,
                emitSpaceToken = emitSpaceToken,
                groupPadZero = enabled,
            )
        }

    fun tokenizeToChunks(
        rawText: String,
        maxInnerTokens: Int = MAX_INNER_TOKENS,
        firstClauseMinWords: Int = if (isPiper) 20 else 10,
    ): List<LongArray> {
        var normalized = MobeiTextNormalizer.normalizeForKokoro(
            Normalizer.normalize(rawText, Normalizer.Form.NFC)
        )
        if (isPiper) {
            // Piper 词表中 `…` 与 `,` 同为停顿符(72)，将三连句号转为逗号避免连读三次句号停顿
            normalized = normalized.replace("...", ",")
        }
        if (normalized.isBlank()) return emptyList()

        val defaultMin = if (isPiper) 20 else 10
        val sentences = MobeiTextNormalizer.splitIntoSentences(
            normalized = normalized,
            minWords = defaultMin,
            maxWords = if (isPiper) 46 else 24,
            firstClauseMinWords = firstClauseMinWords.coerceIn(1, defaultMin),
        ).ifEmpty { listOf(normalized) }

        val allChunks = ArrayList<LongArray>()
        for (sentence in sentences) {
            val ids = tokenizeSentence(sentence)
            if (ids.size > 2) {
                allChunks.addAll(splitChunkIfNeeded(ids, maxInnerTokens))
            }
        }
        return allChunks
    }

    /**
     * 表达型音色（苏心轻语）的韵律规划：把原文切成若干推理单元，并给出每个单元的局部语速放大系数。
     *
     * - **含数字分句局部加速**：含阿拉伯数字读法的分句会被单独切成一个单元，含小数读法（"点"，含小数/温度/百分比/时间）
     *   加速 [NUMBER_BOOST_DECIMAL]，其余整数类加速 [NUMBER_BOOST_INTEGER]；相邻的普通分句仍合并为一个单元，
     *   保持原有"跨逗号连贯合成"的行为；
     * - **长无标点分句微停顿**：超过 [MICRO_PAUSE_MAX_WORDS] 词且正文无停顿标点的超长分句，在词典词边界安全的
     *   平衡位置拆成若干段，非末段末尾补 `,` 让模型拿到延续停顿符，并触发 90ms 的自然换气间隔；
     * - **短句从容收尾**：整段朗读词数不超过 [SHORT_SENTENCE_MAX_WORDS] 时，为各单元追加
     *   [SHORT_SENTENCE_LENGTH_ADD] 的 `length_scale`（基准 1.04 → 1.08，约慢 4%），让句尾不再仓促；
     * - 若整段既无数字分句也无需微停顿，仍返回原文单单元，避免改变分词与跨逗号连贯性。
     */
    internal fun planSpeechUnits(
        rawText: String,
        allowMicroPause: Boolean = true,
        allowNumberSpeedup: Boolean = true,
    ): List<PlannedSpeechUnit> {
        if (rawText.isBlank()) return listOf(PlannedSpeechUnit(rawText))
        val shortAdd = if (countSpokenWords(rawText, rawText.length) <= SHORT_SENTENCE_MAX_WORDS) {
            SHORT_SENTENCE_LENGTH_ADD
        } else {
            0f
        }
        val clauses = splitRawClauses(rawText)
        class ClauseInfo(val raw: String, val numberBoost: Float, val microParts: List<String>?)
        val infos = clauses.map { clause ->
            val boost = if (allowNumberSpeedup) numberBoostFor(clause) else 1f
            val micro = if (allowMicroPause) microSplitClause(clause) else null
            ClauseInfo(clause, boost, micro)
        }
        if (infos.none { it.numberBoost != 1f || it.microParts != null }) {
            return listOf(PlannedSpeechUnit(rawText, shortSentenceLengthAdd = shortAdd))
        }
        val units = ArrayList<PlannedSpeechUnit>()
        val pending = StringBuilder()
        fun flushPending() {
            if (pending.isEmpty()) return
            val text = pending.toString()
            pending.setLength(0)
            if (text.isNotBlank()) units.add(PlannedSpeechUnit(text, 1f, shortAdd))
        }
        for (info in infos) {
            val parts = info.microParts
            if (parts != null) {
                flushPending()
                for ((idx, part) in parts.withIndex()) {
                    val partText = if (idx < parts.lastIndex) part + "," else part
                    val boost = if (allowNumberSpeedup) numberBoostFor(partText) else 1f
                    units.add(PlannedSpeechUnit(partText, boost, shortAdd))
                }
            } else if (info.numberBoost != 1f) {
                flushPending()
                units.add(PlannedSpeechUnit(info.raw, info.numberBoost, shortAdd))
            } else {
                pending.append(info.raw)
            }
        }
        flushPending()
        return units.ifEmpty { listOf(PlannedSpeechUnit(rawText, shortSentenceLengthAdd = shortAdd)) }
    }

    /** 分句是否含数字读法；含"点"（小数/温度/百分比/时间）返回 1.08，其余数字读法 1.04，无数字 1.0。 */
    private fun numberBoostFor(text: String): Float {
        val norm = MobeiTextNormalizer.normalizeWithNumberSpans(Normalizer.normalize(text, Normalizer.Form.NFC))
        if (norm.numberSpans.isEmpty()) return 1.0f
        val hasDecimalReading = norm.numberSpans.any { span -> span.any { norm.text[it] == '点' } }
        return if (hasDecimalReading) NUMBER_BOOST_DECIMAL else NUMBER_BOOST_INTEGER
    }

    /** 对超长无标点分句做平衡微停顿拆分；不需要或找不到安全词边界时返回 null。 */
    private fun microSplitClause(clause: String): List<String>? {
        // 正文结束位置：末尾标点、闭引号/括号与空白不算正文
        var contentEnd = clause.length
        while (contentEnd > 0) {
            val c = clause[contentEnd - 1]
            if (c.isWhitespace() || isClauseBoundaryChar(c) || CLOSING_MARKS.indexOf(c) >= 0 || c == '…' || c == '—') {
                contentEnd--
            } else {
                break
            }
        }
        if (contentEnd <= 0) return null
        val content = clause.substring(0, contentEnd)
        // 含省略号/破折号的停顿已由 splitPausePieces 处理，不再二次拆分
        if (content.any { it == '…' || it == '—' }) return null
        val totalWords = countSpokenWords(content, content.length)
        if (totalWords <= MICRO_PAUSE_MAX_WORDS) return null
        val partsCount = (totalWords + MICRO_PAUSE_MAX_WORDS - 1) / MICRO_PAUSE_MAX_WORDS
        if (partsCount < 2) return null

        val prefixWords = IntArray(contentEnd + 1)
        var inAscii = false
        for (i in 0 until contentEnd) {
            val c = content[i]
            prefixWords[i + 1] = prefixWords[i]
            when {
                MobeiTextNormalizer.isCjk(c) -> {
                    if (inAscii) {
                        prefixWords[i + 1]++
                        inAscii = false
                    }
                    prefixWords[i + 1]++
                }
                c.isLetterOrDigit() -> {
                    if (!inAscii) {
                        prefixWords[i + 1]++
                        inAscii = true
                    }
                }
                else -> inAscii = false
            }
        }

        val boundaries = ArrayList<Int>(partsCount - 1)
        var prevBoundary = 0
        for (partIdx in 0 until partsCount - 1) {
            val remainingParts = partsCount - partIdx
            val wordsAtPrev = prefixWords[prevBoundary]
            val targetWords = (totalWords - wordsAtPrev).toDouble() / remainingParts
            val minWordsAbs = wordsAtPrev + MICRO_PAUSE_MIN_PART_WORDS
            val maxWordsAbs = totalWords - (remainingParts - 1) * MICRO_PAUSE_MIN_PART_WORDS
            var bestP = -1
            var bestScore = Double.MAX_VALUE
            for (p in prevBoundary + 1 until contentEnd) {
                if (!isSafeBreak(content, p)) continue
                val w = prefixWords[p]
                if (w < minWordsAbs || w > maxWordsAbs) continue
                val left = content[p - 1]
                val right = content[p]
                var score = kotlin.math.abs(w - (wordsAtPrev + targetWords))
                if (PREFERRED_BREAK_AFTER.indexOf(left) >= 0) score -= 0.9
                if (PREFERRED_BREAK_BEFORE.indexOf(right) >= 0) score -= 0.8
                if (BAD_BREAK_AFTER.indexOf(left) >= 0) score += 2.0
                if (right == '的' || right == '地' || right == '得' || right == '了' || right == '着' || right == '过') score += 1.5
                if (score < bestScore) {
                    bestScore = score
                    bestP = p
                }
            }
            if (bestP <= prevBoundary) return null
            boundaries.add(bestP)
            prevBoundary = bestP
        }

        val parts = ArrayList<String>(partsCount)
        var start = 0
        for (b in boundaries) {
            val piece = content.substring(start, b).trim()
            if (piece.isEmpty()) return null
            parts.add(piece)
            start = b
        }
        val tailContent = content.substring(start).trim()
        if (tailContent.isEmpty()) return null
        parts.add(tailContent + clause.substring(contentEnd).trimEnd())
        return parts
    }

    /** 边界是否落在词典多字词内部：是则视为不安全断点（避免把"世界/大雪"等词切碎导致读音异常）。 */
    private fun isSafeBreak(text: String, p: Int): Boolean {
        if (p <= 0 || p >= text.length) return false
        if (!MobeiTextNormalizer.isCjk(text[p - 1]) || !MobeiTextNormalizer.isCjk(text[p])) return false
        var runStart = p - 1
        while (runStart > 0 && MobeiTextNormalizer.isCjk(text[runStart - 1])) runStart--
        var runEnd = p + 1
        while (runEnd < text.length && MobeiTextNormalizer.isCjk(text[runEnd])) runEnd++
        val maxLen = minOf(maxPhraseLen, runEnd - runStart)
        for (len in 2..maxLen) {
            val lo = maxOf(runStart, p - len + 1)
            val hi = minOf(p - 1, runEnd - len)
            for (s in lo..hi) {
                if (lexicon.containsKey(text.substring(s, s + len))) return false
            }
        }
        return true
    }

    private fun countSpokenWords(text: String, endExclusive: Int): Int {
        var count = 0
        var inAscii = false
        for (i in 0 until endExclusive) {
            val ch = text[i]
            when {
                MobeiTextNormalizer.isCjk(ch) -> {
                    if (inAscii) {
                        count++
                        inAscii = false
                    }
                    count++
                }
                ch.isLetterOrDigit() -> {
                    if (!inAscii) {
                        count++
                        inAscii = true
                    }
                }
                else -> inAscii = false
            }
        }
        return count
    }

    private fun isClauseBoundaryChar(c: Char): Boolean = c in CLAUSE_PUNCT_CHARS

    /** 原文按标点分句（保留标点与后续闭引号/括号/空白），数字内部的小数点、冒号、千分位逗号不切分。 */
    internal fun splitRawClauses(raw: String): List<String> {
        val out = ArrayList<String>()
        val n = raw.length
        var start = 0
        var i = 0
        while (i < n) {
            if (isClauseBoundaryAt(raw, i)) {
                var j = i + 1
                while (j < n && isClauseBoundaryAt(raw, j)) j++
                while (j < n && (CLOSING_MARKS.indexOf(raw[j]) >= 0 || raw[j].isWhitespace())) j++
                out.add(raw.substring(start, j))
                start = j
                i = j
            } else {
                i++
            }
        }
        if (start < n) out.add(raw.substring(start))
        return out.ifEmpty { listOf(raw) }
    }

    private fun isClauseBoundaryAt(s: String, i: Int): Boolean {
        val c = s[i]
        return when (c) {
            '，', '。', '！', '？', '；', '、', '：', '!', '?', ';' -> true
            ',', '.', ':' -> !isDigitAdjacent(s, i)
            else -> false
        }
    }

    private fun isDigitAdjacent(s: String, i: Int): Boolean =
        (i > 0 && s[i - 1].isDigit()) || (i + 1 < s.length && s[i + 1].isDigit())

    internal fun tokenizeSentence(sentence: String): LongArray {
        val words = splitIntoWords(sentence)
        if (words.isEmpty()) return LongArray(0)

        val ids = ArrayList<Long>(words.size * 3 + 2)
        ids.add(bosId)

        fun appendId(tid: Long) {
            if (tid == 0L && groupPadZero && ids.lastOrNull() == 0L) {
                return
            }
            ids.add(tid)
            if (groupPadZero && tid in 64L..72L) {
                ids.add(0L)
            }
        }

        fun emitIpaString(ipa: String) {
            for (ch in ipa) {
                tokenStr2Id[ch.toString()]?.let { appendId(it.toLong()) }
            }
        }

        val n = words.size
        fun peekNextToneId(startIdx: Int): Int? {
            if (startIdx >= n) return null
            val firstWord = words[startIdx]
            if (firstWord == " " || isPunctuation(firstWord)) return null
            val maxLook = minOf(maxPhraseLen, n - startIdx)
            val sbLook = StringBuilder()
            for (len in maxLook downTo 1) {
                sbLook.setLength(0)
                var valid = true
                for (k in startIdx until startIdx + len) {
                    val part = words[k]
                    if (part == " " || isPunctuation(part)) {
                        valid = false
                        break
                    }
                    val prevCjk = sbLook.isNotEmpty() && MobeiTextNormalizer.isCjk(sbLook.last())
                    val currCjk = part.isNotEmpty() && MobeiTextNormalizer.isCjk(part[0])
                    if (k > startIdx && !(prevCjk && currCjk)) sbLook.append(' ')
                    sbLook.append(part.lowercase())
                }
                if (!valid) continue
                val entry = lexicon[sbLook.toString()]
                if (entry != null) {
                    return entry.firstOrNull { it in 64..68 }
                }
            }
            return null
        }

        fun resolvePhones(vararg phones: String): IntArray? {
            val out = IntArray(phones.size)
            for (idx in phones.indices) {
                out[idx] = tokenStr2Id[phones[idx]] ?: return null
            }
            return out
        }

        fun resolveContextualOverride(idx: Int, ch: String): IntArray? {
            if (!isPiper) return null
            val prev1 = words.getOrNull(idx - 1)?.singleOrNull()
            val prev2 = words.getOrNull(idx - 2)?.singleOrNull()
            val next1 = words.getOrNull(idx + 1)?.singleOrNull()
            val prevCtx = buildString(4) {
                for (k in maxOf(0, idx - 4) until idx) {
                    val p = words[k]
                    if (p.length == 1 && MobeiTextNormalizer.isCjk(p[0])) append(p) else setLength(0)
                }
            }
            return when (ch) {
                "地" -> {
                    val isRedup = prev1 != null && prev2 != null && prev1 == prev2 && MobeiTextNormalizer.isCjk(prev1)
                    val isAdvPrefix = ADVERBIAL_DE_PREFIXES.any { prevCtx.endsWith(it) }
                    val isGeneralAdvDe = prev1 != null && next1 != null &&
                        MobeiTextNormalizer.isCjk(prev1) && MobeiTextNormalizer.isCjk(next1) &&
                        prev1 !in NOUN_DI_PREV_CHARS && next1 !in NOUN_DI_NEXT_CHARS
                    if (isRedup || isAdvPrefix || isGeneralAdvDe) resolvePhones("d", "e", "5") else null
                }
                "得" -> {
                    val modalBlockedPrev = prev1 != null && prev1 in "值觉记舍懒显变免省恨巴获求赢懂"
                    val isModalPrev = prev1 != null && prev1 in "总非真还就我你他她它" && !modalBlockedPrev
                    val isModalNext = next1 != null && next1 in "先去走回跑找想说问看听写做吃喝穿用拿放让把给等赶马立好有要能花用靠重离"
                    val isVerbCompPrev = (prev1 != null && prev1 in VERB_COMPLEMENT_PREV_CHARS) ||
                        prevCtx.endsWith("明白") || prevCtx.endsWith("清楚") || prevCtx.endsWith("糊涂") ||
                        prevCtx.endsWith("高兴") || prevCtx.endsWith("开心") || prevCtx.endsWith("紧张")
                    val compBlockedNext = next1 == null || next1 in "了到出住过以失罪胜意计手当力分主空宠道"
                    when {
                        !modalBlockedPrev && (isModalPrev && next1 != null && MobeiTextNormalizer.isCjk(next1) && !compBlockedNext || (prev1 == null || prev1 !in VERB_COMPLEMENT_PREV_CHARS) && isModalNext) ->
                            resolvePhones("d", "ei", "3")
                        isVerbCompPrev && next1 != null && MobeiTextNormalizer.isCjk(next1) && !compBlockedNext ->
                            resolvePhones("d", "e", "5")
                        else -> null
                    }
                }
                "传" -> {
                    val isBioTitle = prev1 != null && prev1 in "自外小别列正秘家言野评水传"
                    val isVerbNext = next1 != null && next1 in "出来去开回递音神给到入达扬诵闻播话令召唤送承授世染统真热感动"
                    if (!isBioTitle && isVerbNext) resolvePhones("ch", "uan", "2") else null
                }
                "差" -> {
                    if (next1 != null && next1 in "点一不太很多劲评别距价错额强池" && prev1 !in listOf('出', '公', '钦', '参')) {
                        resolvePhones("ch", "a", "4")
                    } else null
                }
                else -> null
            }
        }

        var i = 0
        val spaceId = tokenStr2Id[" "]
        while (i < n) {
            val w = words[i]
            if (w == " ") {
                val shouldEmit = emitSpaceToken || (
                    groupPadZero &&
                        words.getOrNull(i - 1)?.let { prev -> prev.isNotEmpty() && !MobeiTextNormalizer.isCjk(prev[0]) && !isPunctuation(prev) } == true &&
                        words.getOrNull(i + 1)?.let { next -> next.isNotEmpty() && !MobeiTextNormalizer.isCjk(next[0]) && !isPunctuation(next) } == true
                    )
                if (shouldEmit && spaceId != null) appendId(spaceId.toLong())
                i++
                continue
            }
            if (isPunctuation(w)) {
                tokenStr2Id[w]?.let { appendId(it.toLong()) }
                i++
                continue
            }

            // 最长词前向匹配（中文多字变调词库 + 英文词组）
            var matched = false
            val maxTry = minOf(maxPhraseLen, n - i)
            val sb = StringBuilder()
            for (len in maxTry downTo 1) {
                sb.setLength(0)
                var valid = true
                for (j in i until i + len) {
                    val part = words[j]
                    if (part == " " || isPunctuation(part)) {
                        valid = false
                        break
                    }
                    val prevCjk = sb.isNotEmpty() && MobeiTextNormalizer.isCjk(sb.last())
                    val currCjk = part.isNotEmpty() && MobeiTextNormalizer.isCjk(part[0])
                    if (j > i && !(prevCjk && currCjk)) {
                        sb.append(' ')
                    }
                    sb.append(part.lowercase())
                }
                if (!valid) continue
                val found = lexicon[sb.toString()]
                if (found != null) {
                    if (isPiper && len == 1 && (w == "一" || w == "不")) {
                        val prevCh = words.getOrNull(i - 1)?.singleOrNull()
                        val nextTone = peekNextToneId(i + 1)
                        val overrideTone = when {
                            w == "不" && nextTone == 67 -> 65 // bú + 4声
                            w == "一" && prevCh != null && prevCh in "第初十零一二三四五六七八九" -> 64 // 序数/基数读 yī
                            w == "一" && nextTone == 67 -> 65 // yí + 4声
                            w == "一" && nextTone != null && nextTone in 64..66 -> 67 // yì + 1/2/3声
                            w == "一" && nextTone == null -> 64 // 孤立/句末读 yī
                            else -> null
                        }
                        var replaced = false
                        for (tid in found) {
                            if (!replaced && overrideTone != null && tid in 64..68) {
                                appendId(overrideTone.toLong())
                                replaced = true
                            } else {
                                appendId(tid.toLong())
                            }
                        }
                    } else if (isPiper && len == 1) {
                        val contextual = resolveContextualOverride(i, w)
                        val emitArr = contextual ?: found
                        val nextW = words.getOrNull(i + 1)
                        val isTone3Redup = contextual == null && w.length == 1 && MobeiTextNormalizer.isCjk(w[0]) &&
                            nextW == w && emitArr.any { it == 66 }
                        if (isTone3Redup) {
                            var sandhiDone = false
                            for (tid in emitArr) {
                                if (!sandhiDone && tid == 66) {
                                    appendId(65L) // AA 叠词三声连读变二声（如 缓缓/紧紧/好好）
                                    sandhiDone = true
                                } else {
                                    appendId(tid.toLong())
                                }
                            }
                        } else {
                            for (tid in emitArr) appendId(tid.toLong())
                        }
                    } else {
                        for (tid in found) appendId(tid.toLong())
                    }
                    i += len
                    matched = true
                    break
                }
            }

            if (!matched) {
                if (w.any { MobeiTextNormalizer.isCjk(it) }) {
                    for (ch in w) {
                        val hit = lexicon[ch.toString()]
                        if (hit != null) {
                            for (tid in hit) appendId(tid.toLong())
                        }
                    }
                } else {
                    val subParts = w.split('-').filter { it.isNotBlank() }
                    if (w.contains('-') && subParts.isNotEmpty()) {
                        for (part in subParts) {
                            val lowerPart = part.lowercase()
                            val hit = lexicon[lowerPart]
                            if (hit != null) {
                                for (tid in hit) appendId(tid.toLong())
                            } else if (hasEnglishIpa) {
                                val ipaWord = PIPER_EN_IPA_WORDS[lowerPart]
                                if (ipaWord != null) {
                                    emitIpaString(ipaWord)
                                } else if (lowerPart.length in 1..8 && lowerPart.all { it in 'a'..'z' }) {
                                    for (ch in lowerPart) {
                                        PIPER_EN_LETTER_IPA[ch]?.let { emitIpaString(it) }
                                    }
                                }
                            }
                        }
                    } else {
                        val lower = w.lowercase()
                        val hit = lexicon[lower]
                        if (hit != null) {
                            for (tid in hit) appendId(tid.toLong())
                        } else if (hasEnglishIpa) {
                            val ipaWord = PIPER_EN_IPA_WORDS[lower]
                            if (ipaWord != null) {
                                emitIpaString(ipaWord)
                            } else if (lower.length in 1..8 && lower.all { it in 'a'..'z' }) {
                                for (ch in lower) {
                                    PIPER_EN_LETTER_IPA[ch]?.let { emitIpaString(it) }
                                }
                            }
                        } else if (lower.length in 1..6 && lower.all { it in 'a'..'z' }) {
                            // 未知缩写按字母回退（如 AI / VIP /App）
                            for (ch in lower) {
                                val letterPhones = lexicon[ch.toString()]
                                if (letterPhones != null) {
                                    for (tid in letterPhones) appendId(tid.toLong())
                                }
                            }
                        }
                    }
                }
                i++
            }
        }

        if (isPiper) {
            // 通用普通话连续上声（三声 66）变调：句内不被标点隔开的连续三声按韵律分组变为二声（65）
            // 如 3+3 -> 2+3（握紧手中/我得先走），3+3+3 -> 2+2+3，3+3+3+3 -> 2+3+2+3（我得赶紧）
            val run = ArrayList<Int>(8)
            fun flushTone3Run() {
                val k = run.size
                if (k == 2) {
                    ids[run[0]] = 65L
                } else if (k == 3) {
                    ids[run[0]] = 65L
                    ids[run[1]] = 65L
                } else if (k == 4) {
                    ids[run[0]] = 65L
                    ids[run[2]] = 65L
                } else if (k >= 5) {
                    for (m in 0 until k - 1) {
                        if (m % 2 == 0 || m == k - 2) ids[run[m]] = 65L
                    }
                }
                run.clear()
            }
            for (pos in ids.indices) {
                val tid = ids[pos]
                when (tid) {
                    66L -> run.add(pos)
                    64L, 65L, 67L, 68L, 69L, 70L, 71L, 72L -> flushTone3Run()
                }
            }
            flushTone3Run()
        }

        // 确保句末保留停顿标点以稳定语音收尾
        val trimmed = sentence.trimEnd()
        if (trimmed.isNotEmpty()) {
            val lastCharStr = trimmed.last().toString()
            if (isPunctuation(lastCharStr)) {
                val pId = tokenStr2Id[lastCharStr]?.toLong()
                val alreadyHasTail = pId != null && (
                    (ids.size >= 2 && ids[ids.lastIndex] == pId) ||
                        (groupPadZero && ids.size >= 3 && ids[ids.lastIndex] == 0L && ids[ids.lastIndex - 1] == pId)
                    )
                if (pId != null && !alreadyHasTail) {
                    appendId(pId)
                }
            }
        }

        ids.add(eosId)
        return ids.toLongArray()
    }

    private fun splitIntoWords(text: String): List<String> {
        val words = ArrayList<String>(text.length)
        var start = -1
        for (idx in text.indices) {
            val c = text[idx]
            when {
                c == ' ' || c == '\t' || c == '\n' || c == '\r' -> {
                    if (start >= 0) {
                        words.add(text.substring(start, idx))
                        start = -1
                    }
                    words.add(" ")
                }
                c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':' ||
                    MobeiTextNormalizer.isCjk(c) -> {
                    if (start >= 0) {
                        words.add(text.substring(start, idx))
                        start = -1
                    }
                    words.add(c.toString())
                }
                else -> {
                    if (start < 0) start = idx
                }
            }
        }
        if (start >= 0) {
            words.add(text.substring(start))
        }
        return words
    }

    private fun splitChunkIfNeeded(ids: LongArray, maxInnerTokens: Int): List<LongArray> {
        val innerLen = ids.size - 2
        if (innerLen <= maxInnerTokens) return listOf(ids)

        val chunks = ArrayList<LongArray>()
        var pos = 1
        val end = ids.size - 1
        val frontPad = ids[0]
        val backPad = ids[ids.lastIndex]
        while (pos < end) {
            var chunkEnd = minOf(pos + maxInnerTokens, end)
            if (chunkEnd < end && breakTokenIds.isNotEmpty()) {
                for (k in chunkEnd downTo pos + 1) {
                    if (ids[k - 1].toInt() in breakTokenIds) {
                        chunkEnd = k
                        break
                    }
                }
            }
            val chunk = LongArray((chunkEnd - pos) + 2)
            chunk[0] = frontPad
            var outIdx = 1
            for (k in pos until chunkEnd) {
                chunk[outIdx++] = ids[k]
            }
            chunk[outIdx] = backPad
            chunks.add(chunk)
            pos = chunkEnd
        }
        return chunks
    }

    private fun isPunctuation(s: String): Boolean =
        s.length == 1 && s[0] in charArrayOf(',', '.', ';', ':', '!', '?')

    companion object {
        const val MAX_INNER_TOKENS = 480

        /** 长无标点分句微停顿阈值：超过该词数则按此上限平衡拆分。 */
        const val MICRO_PAUSE_MAX_WORDS = 22
        const val MICRO_PAUSE_MIN_PART_WORDS = 4

        /** 含数字分句的局部语速放大系数（整数类 / 含"点"的小数·温度·百分比·时间类）。 */
        const val NUMBER_BOOST_INTEGER = 1.04f
        const val NUMBER_BOOST_DECIMAL = 1.08f

        /** 短句从容收尾：整段不超过该朗读词数时，追加的 length_scale（基准 1.04 → 1.08，约慢 4%）。 */
        const val SHORT_SENTENCE_MAX_WORDS = 10
        const val SHORT_SENTENCE_LENGTH_ADD = 0.04f

        private val CLAUSE_PUNCT_CHARS = charArrayOf('，', ',', '。', '.', '！', '!', '？', '?', '；', ';', '、', '：', ':')
        private const val CLOSING_MARKS = "”’」』）)》】\"'"
        private const val PREFERRED_BREAK_AFTER = "的了着过地得吗呢吧啊呀嘛么和与及或而但却就都也又还很最太更把被让给对向从往于在是有时后前里中上来去说道想看见听走站坐起住开放下出进回"
        private const val PREFERRED_BREAK_BEFORE = "把被和与及或而但却就都也又还很最太更对向从往于在让给使叫同跟"
        private const val BAD_BREAK_AFTER = "不没很太最更挺真"
        private const val BIN_MAGIC = 0x4D424C58 // "MBLX"
        private const val BIN_VERSION = 1

        fun load(
            tokensFile: File,
            zhLexiconFile: File,
            enLexiconFile: File? = null,
            isPiper: Boolean = false,
            groupPadZero: Boolean = false,
        ): MobeiLexicon {
            val tokenStr2Id = HashMap<String, Int>(256)
            tokensFile.bufferedReader(Charsets.UTF_8).useLines { lines ->
                for (rawLine in lines) {
                    if (rawLine.isBlank()) continue
                    val lastSpace = rawLine.lastIndexOf(' ')
                    if (lastSpace < 0) continue
                    val id = rawLine.substring(lastSpace + 1).trim().toIntOrNull() ?: continue
                    val rawSym = rawLine.substring(0, lastSpace)
                    val sym = if (rawSym.all { it == ' ' }) " " else rawSym.trim()
                    if (sym.isNotEmpty()) {
                        tokenStr2Id[sym] = id
                    }
                }
            }

            val cacheFile = File(
                zhLexiconFile.parentFile,
                if (isPiper) ".mobei_piper_lex_v2.bin" else ".mobei_kokoro_lex_v1.bin"
            )
            val cached = runCatching {
                tryLoadBinaryCache(cacheFile, tokensFile, zhLexiconFile, enLexiconFile, isPiper)
            }.getOrNull()

            val lexicon: HashMap<String, IntArray>
            var maxPhraseLen = 1
            if (cached != null) {
                lexicon = cached.first
                maxPhraseLen = cached.second
            } else {
                lexicon = HashMap(128_000)

                fun parseLexiconFile(file: File, allowEnglishPhraseLen: Boolean) {
                    if (!file.exists()) return
                    file.bufferedReader(Charsets.UTF_8, 65536).useLines { lines ->
                        for (line in lines) {
                            if (line.isBlank()) continue
                            val trimmed = line.trim()
                            val firstWs = trimmed.indexOfFirst { it == ' ' || it == '\t' }
                            if (firstWs <= 0) continue
                            val word = trimmed.substring(0, firstWs).lowercase()
                            val phonePart = trimmed.substring(firstWs + 1).trim()
                            if (phonePart.isEmpty()) continue

                            val tokens = phonePart.split(' ', '\t')
                            val idList = ArrayList<Int>(tokens.size)
                            for (tok in tokens) {
                                if (tok.isEmpty()) continue
                                val id = tokenStr2Id[tok]
                                if (id != null) {
                                    idList.add(id)
                                } else if (!isPiper) {
                                    for (c in tok) {
                                        tokenStr2Id[c.toString()]?.let { subId ->
                                            idList.add(subId)
                                        }
                                    }
                                }
                            }
                            if (idList.isNotEmpty()) {
                                val finalIds = idList.toIntArray()
                                if (!lexicon.containsKey(word)) {
                                    lexicon[word] = finalIds
                                }
                                if (allowEnglishPhraseLen || word.any { MobeiTextNormalizer.isCjk(it) }) {
                                    val wordLen = if (word.any { MobeiTextNormalizer.isCjk(it) }) word.length else 1
                                    if (wordLen > maxPhraseLen) {
                                        maxPhraseLen = wordLen
                                    }
                                }
                            }
                        }
                    }
                }

                parseLexiconFile(zhLexiconFile, allowEnglishPhraseLen = false)
                if (enLexiconFile != null && enLexiconFile.exists()) {
                    parseLexiconFile(enLexiconFile, allowEnglishPhraseLen = true)
                }

                runCatching {
                    saveBinaryCache(cacheFile, tokensFile, zhLexiconFile, enLexiconFile, isPiper, maxPhraseLen, lexicon)
                }
            }

            if (isPiper && lexicon.size > 100) {
                maxPhraseLen = maxOf(maxPhraseLen, injectNovelCompoundFallbacks(lexicon, tokenStr2Id))
            }

            val bosId = if (isPiper) (tokenStr2Id["^"] ?: 1).toLong() else 0L
            val eosId = if (isPiper) (tokenStr2Id["$"] ?: 2).toLong() else 0L
            val breakChars = if (isPiper) {
                listOf(",", ".", "!", "?", ";", ":", "—", "…", "_")
            } else {
                listOf(" ", ",", ".", "!", "?", ";", ":", "—", "…")
            }
            val breakTokenIds = breakChars.mapNotNull { tokenStr2Id[it] }.toSet()

            return MobeiLexicon(
                tokenStr2Id = tokenStr2Id,
                lexicon = lexicon,
                maxPhraseLen = maxPhraseLen.coerceIn(1, 16),
                breakTokenIds = breakTokenIds,
                isPiper = isPiper,
                bosId = bosId,
                eosId = eosId,
                emitSpaceToken = !isPiper,
                groupPadZero = groupPadZero,
            )
        }

        private fun tryLoadBinaryCache(
            cacheFile: File,
            tokensFile: File,
            zhLexiconFile: File,
            enLexiconFile: File?,
            isPiper: Boolean,
        ): Pair<HashMap<String, IntArray>, Int>? {
            if (!cacheFile.isFile || cacheFile.length() < 64L) return null
            val bytes = cacheFile.readBytes()
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (buf.int != BIN_MAGIC) return null
            if (buf.int != BIN_VERSION) return null
            if (buf.int != (if (isPiper) 1 else 0)) return null
            if (buf.long != tokensFile.length() || buf.long != tokensFile.lastModified()) return null
            if (buf.long != zhLexiconFile.length() || buf.long != zhLexiconFile.lastModified()) return null
            val enLen = enLexiconFile?.takeIf { it.exists() }?.length() ?: -1L
            val enMtime = enLexiconFile?.takeIf { it.exists() }?.lastModified() ?: -1L
            if (buf.long != enLen || buf.long != enMtime) return null

            val maxPhraseLen = buf.int
            val entryCount = buf.int
            if (entryCount <= 0 || entryCount > 2_000_000) return null

            val map = HashMap<String, IntArray>((entryCount * 4 / 3) + 16)
            for (idx in 0 until entryCount) {
                if (buf.remaining() < 3) return null
                val wordLen = buf.short.toInt() and 0xFFFF
                if (wordLen <= 0 || buf.remaining() < wordLen + 1) return null
                val wordPos = buf.position()
                val word = String(bytes, wordPos, wordLen, Charsets.UTF_8)
                buf.position(wordPos + wordLen)
                val phoneCount = buf.get().toInt() and 0xFF
                if (buf.remaining() < phoneCount * 2) return null
                val phones = IntArray(phoneCount)
                for (p in 0 until phoneCount) {
                    phones[p] = buf.short.toInt() and 0xFFFF
                }
                map[word] = phones
            }
            if (buf.hasRemaining()) return null
            return map to maxPhraseLen
        }

        private fun saveBinaryCache(
            cacheFile: File,
            tokensFile: File,
            zhLexiconFile: File,
            enLexiconFile: File?,
            isPiper: Boolean,
            maxPhraseLen: Int,
            lexicon: Map<String, IntArray>,
        ) {
            if (lexicon.isEmpty()) return
            var totalPayload = 68 // 12 (magic/ver/flag) + 48 (6 longs) + 8 (maxPhrase/count)
            val entries = ArrayList<Pair<ByteArray, IntArray>>(lexicon.size)
            for ((k, v) in lexicon) {
                val kb = k.toByteArray(Charsets.UTF_8)
                if (kb.isEmpty() || kb.size > 65535 || v.size > 255) return
                for (tid in v) {
                    if (tid < 0 || tid > 65535) return
                }
                entries.add(kb to v)
                totalPayload += 3 + kb.size + v.size * 2
            }

            val buf = ByteBuffer.allocate(totalPayload).order(ByteOrder.LITTLE_ENDIAN)
            buf.putInt(BIN_MAGIC)
            buf.putInt(BIN_VERSION)
            buf.putInt(if (isPiper) 1 else 0)
            buf.putLong(tokensFile.length())
            buf.putLong(tokensFile.lastModified())
            buf.putLong(zhLexiconFile.length())
            buf.putLong(zhLexiconFile.lastModified())
            val enLen = enLexiconFile?.takeIf { it.exists() }?.length() ?: -1L
            val enMtime = enLexiconFile?.takeIf { it.exists() }?.lastModified() ?: -1L
            buf.putLong(enLen)
            buf.putLong(enMtime)
            buf.putInt(maxPhraseLen)
            buf.putInt(entries.size)
            for ((kb, phones) in entries) {
                buf.putShort(kb.size.toShort())
                buf.put(kb)
                buf.put(phones.size.toByte())
                for (tid in phones) {
                    buf.putShort(tid.toShort())
                }
            }

            val tmpFile = File(cacheFile.parentFile, "${cacheFile.name}.tmp")
            tmpFile.writeBytes(buf.array())
            if (cacheFile.exists()) cacheFile.delete()
            if (!tmpFile.renameTo(cacheFile)) {
                cacheFile.writeBytes(buf.array())
                tmpFile.delete()
            }
        }

        fun parseTokensFromPiperJson(jsonFile: File): String? {
            if (!jsonFile.isFile) return null
            val raw = runCatching { jsonFile.readText(Charsets.UTF_8) }.getOrNull() ?: return null
            val keyIdx = raw.indexOf("\"phoneme_id_map\"")
            if (keyIdx < 0) return null
            val objStart = raw.indexOf('{', keyIdx)
            if (objStart < 0) return null

            val pairs = ArrayList<Pair<String, Int>>(260)
            var i = objStart + 1
            val n = raw.length
            while (i < n) {
                while (i < n && (raw[i].isWhitespace() || raw[i] == ',')) i++
                if (i >= n || raw[i] == '}') break
                if (raw[i] != '"') {
                    i++
                    continue
                }
                i++
                val symSb = StringBuilder()
                while (i < n) {
                    val c = raw[i++]
                    if (c == '"') break
                    if (c == '\\' && i < n) {
                        when (val esc = raw[i++]) {
                            '"', '\\', '/' -> symSb.append(esc)
                            'n' -> symSb.append('\n')
                            'r' -> symSb.append('\r')
                            't' -> symSb.append('\t')
                            'u' -> {
                                if (i + 4 <= n) {
                                    val code = raw.substring(i, i + 4).toIntOrNull(16)
                                    if (code != null) symSb.append(code.toChar())
                                    i += 4
                                }
                            }
                            else -> symSb.append(esc)
                        }
                    } else {
                        symSb.append(c)
                    }
                }
                while (i < n && raw[i] != '[') {
                    if (raw[i] == '}') break
                    i++
                }
                if (i >= n || raw[i] != '[') break
                i++
                while (i < n && raw[i].isWhitespace()) i++
                val numStart = i
                while (i < n && raw[i].isDigit()) i++
                val id = if (i > numStart) raw.substring(numStart, i).toIntOrNull() else null
                val arrEnd = raw.indexOf(']', i)
                if (arrEnd < 0) break
                i = arrEnd + 1

                val sym = symSb.toString()
                if (id != null && sym.isNotEmpty() && '\n' !in sym && '\r' !in sym) {
                    pairs.add(sym to id)
                }
            }
            if (pairs.size < 50) return null
            return buildString(pairs.size * 8) {
                for ((sym, id) in pairs.sortedBy { it.second }) {
                    append(sym).append(' ').append(id).append('\n')
                }
            }
        }

        private val PIPER_EN_LETTER_IPA = mapOf(
            'a' to "ˈeɪ",
            'b' to "bˈiː",
            'c' to "sˈiː",
            'd' to "dˈiː",
            'e' to "ˈiː",
            'f' to "ˈɛf",
            'g' to "ʤˈiː",
            'h' to "ˈeɪtʃ",
            'i' to "ˈaɪ",
            'j' to "ʤˈeɪ",
            'k' to "kˈeɪ",
            'l' to "ˈɛl",
            'm' to "ˈɛm",
            'n' to "ˈɛn",
            'o' to "ˈoʊ",
            'p' to "pˈiː",
            'q' to "kjˈuː",
            'r' to "ˈɑːɹ",
            's' to "ˈɛs",
            't' to "tˈiː",
            'u' to "jˈuː",
            'v' to "vˈiː",
            'w' to "dˈʌbəljˌuː",
            'x' to "ˈɛks",
            'y' to "wˈaɪ",
            'z' to "zˈiː",
        )

        private val PIPER_EN_IPA_WORDS = mapOf(
            "ok" to "oʊkˈeɪ",
            "yes" to "jˈɛs",
            "no" to "nˈoʊ",
            "bye" to "bˈaɪ",
            "hello" to "həlˈoʊ",
            "hi" to "hˈaɪ",
            "sorry" to "sˈɑːɹi",
            "thanks" to "θˈæŋks",
            "good" to "ɡˈʊd",
            "nice" to "nˈaɪs",
            "cool" to "kˈuːl",
            "god" to "ɡˈɑːd",
            "boss" to "bˈɑːs",
            "bug" to "bˈʌɡ",
            "app" to "ˈæp",
            "pro" to "pɹˈoʊ",
            "max" to "mˈæks",
            "plus" to "plˈʌs",
            "mini" to "mˈɪni",
            "level" to "lˈɛvəl",
            "skill" to "skˈɪl",
            "wifi" to "wˈaɪfˈaɪ",
            "oppo" to "ˈɑːpoʊ",
            "vivo" to "vˈiːvoʊ",
            "android" to "ˈændɹɔɪd",
            "ios" to "ˌaɪoʊˈɛs",
            "ram" to "ɹˈæm",
        )

        private val ADVERBIAL_DE_PREFIXES = setOf(
            "猛", "逐渐", "渐渐", "不停", "不断", "不住", "不由", "拼命", "迅速", "飞快", "径直",
            "冷静", "平静", "温柔", "惊愕", "疑惑", "愤怒", "无奈", "失望", "下意识",
            "警觉", "警惕", "悄无声息", "缓缓", "轻声", "低声", "沉声", "急忙", "连忙", "小心", "仔细",
            "不动声色", "若无其事", "情不自禁", "不由自主", "小心翼翼", "毫不犹豫", "若有所思",
        )

        private const val NOUN_DI_PREV_CHARS =
            "天大土原本外内各两此某圣禁宝绝空平草雪山湿荒野沙泥水陆盆场阵基墓腹余境田一满遍落倒跪趴躺坐贴扫拖擦种耕翻占圈卖买租批在到离驻守"

        private const val NOUN_DI_NEXT_CHARS =
            "面方下上表层球图震主狱牢位理盘界势窖洞铁标名租皮契基雷瓜毯步点区道"

        private const val VERB_COMPLEMENT_PREV_CHARS =
            "跑走说笑哭喊叫看听写做打吓惊气急累疼痛慌忙抓站坐飞吃喝长变显滑摔热冷好坏快慢高低多少远近亮暗懂惨重轻稳准"

        private val PIPER_NOVEL_COMPOUND_FALLBACKS = mapOf(
            "传来" to arrayOf("ch", "uan", "2", "l", "ai", "2"),
            "传出" to arrayOf("ch", "uan", "2", "ch", "u", "1"),
            "传回" to arrayOf("ch", "uan", "2", "h", "ui", "2"),
            "传开" to arrayOf("ch", "uan", "2", "k", "ai", "1"),
            "传到" to arrayOf("ch", "uan", "2", "d", "ao", "4"),
            "传给" to arrayOf("ch", "uan", "2", "g", "ei", "3"),
            "传音" to arrayOf("ch", "uan", "2", "Ø", "in", "1"),
            "传话" to arrayOf("ch", "uan", "2", "h", "ua", "4"),
            "传唤" to arrayOf("ch", "uan", "2", "h", "uan", "4"),
            "传授" to arrayOf("ch", "uan", "2", "sh", "ou", "4"),
            "差点儿" to arrayOf("ch", "a", "4", "d", "ian", "3", "Ø", "er", "5"),
            "猛地" to arrayOf("m", "eng", "3", "d", "e", "5"),
            "渐渐地" to arrayOf("j", "ian", "4", "j", "ian", "4", "d", "e", "5"),
            "慢慢地" to arrayOf("m", "an", "4", "m", "an", "4", "d", "e", "5"),
            "轻轻地" to arrayOf("q", "ing", "1", "q", "ing", "1", "d", "e", "5"),
            "冷冷地" to arrayOf("l", "eng", "2", "l", "eng", "3", "d", "e", "5"),
            "缓缓" to arrayOf("h", "uan", "2", "h", "uan", "3"),
            "缓缓地" to arrayOf("h", "uan", "2", "h", "uan", "3", "d", "e", "5"),
            "紧紧地" to arrayOf("j", "in", "2", "j", "in", "3", "d", "e", "5"),
            "狠狠地" to arrayOf("h", "en", "2", "h", "en", "3", "d", "e", "5"),
            "悄悄地" to arrayOf("q", "iao", "1", "q", "iao", "1", "d", "e", "5"),
            "静静地" to arrayOf("j", "ing", "4", "j", "ing", "4", "d", "e", "5"),
            "不停地" to arrayOf("b", "u", "4", "t", "ing", "2", "d", "e", "5"),
            "不断地" to arrayOf("b", "u", "2", "d", "uan", "4", "d", "e", "5"),
            "不住地" to arrayOf("b", "u", "2", "zh", "u", "4", "d", "e", "5"),
            "微微地" to arrayOf("w", "ei", "1", "w", "ei", "1", "d", "e", "5"),
            "淡淡地" to arrayOf("d", "an", "4", "d", "an", "4", "d", "e", "5"),
            "深深地" to arrayOf("sh", "en", "1", "sh", "en", "1", "d", "e", "5"),
            "默默地" to arrayOf("m", "o", "4", "m", "o", "4", "d", "e", "5"),
            "变得" to arrayOf("b", "ian", "4", "d", "e", "5"),
            "隐藏" to arrayOf("Ø", "in", "3", "c", "ang", "2"),
            "露出" to arrayOf("l", "u", "4", "ch", "u", "1"),
        )

        private fun injectNovelCompoundFallbacks(
            lexicon: HashMap<String, IntArray>,
            tokenStr2Id: Map<String, Int>,
        ): Int {
            val sepId = tokenStr2Id["_"]
            var maxAddedLen = 1
            for ((word, phones) in PIPER_NOVEL_COMPOUND_FALLBACKS) {
                if (lexicon.containsKey(word)) continue
                val ids = ArrayList<Int>(phones.size + phones.size / 3)
                var valid = true
                for (p in phones) {
                    val tid = tokenStr2Id[p]
                    if (tid == null) {
                        valid = false
                        break
                    }
                    ids.add(tid)
                    if (sepId != null && p in listOf("1", "2", "3", "4", "5")) {
                        ids.add(sepId)
                    }
                }
                if (valid && ids.isNotEmpty()) {
                    lexicon[word] = ids.toIntArray()
                    if (word.length > maxAddedLen) maxAddedLen = word.length
                }
            }
            return maxAddedLen
        }
    }
}
