package com.storm.mobei.tts.core

/**
 * 漠北本地 TTS 中文小说文本规范化器（纯 Kotlin 零外部 FST 依赖）：
 * - 全角数字转半角
 * - 日期、年份、章节序号（第128章）、小数、百分比、倍率、长编号/电话规范为中文读法
 * - 标点归一化并按最长句长限度切分长句
 */
object MobeiTextNormalizer {

    private val DIGITS = charArrayOf('零', '一', '二', '三', '四', '五', '六', '七', '八', '九')
    private val UNITS = arrayOf("", "十", "百", "千")
    private val BIG_UNITS = arrayOf("", "万", "亿", "兆")

    private val FULL_DATE_REGEX = Regex("""(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?""")
    private val YEAR_REGEX = Regex("""(\d{4})年""")
    private val TIME_REGEX = Regex("""(?<![:/\d])([01]?\d|2[0-3]):([0-5]\d)(?![:\d])""")
    private val CELSIUS_REGEX = Regex("""(-?\d+(?:\.\d+)?)\s*℃""")
    private val PERCENT_REGEX = Regex("""(-?\d+(?:\.\d+)?)%""")
    private val SPEED_REGEX = Regex("""(\d+(?:\.\d+)?)[xX倍]""")
    private val CHAPTER_REGEX = Regex("""第(\d+)(章|回|话|卷|集|节|条|页|名|位|次|天|年|个)""")
    private val DECIMAL_REGEX = Regex("""(-?)(\d+)\.(\d+)""")
    private val INTEGER_REGEX = Regex("""(-?)(\d+)""")

    /** 规范化后的文本 + 数字读法片段（[numberSpans] 为 [text] 中由阿拉伯数字/温度/百分比/时间等替换产生的字符区间）。 */
    data class NormalizedText(val text: String, val numberSpans: List<IntRange>)

    private const val SPAN_START = '\uE000'
    private const val SPAN_END = '\uE001'

    fun normalizeForKokoro(raw: String): String = normalizeInternal(raw, recordSpans = false).first

    /**
     * 与 [normalizeForKokoro] 输出完全一致，同时记录数字读法片段，供韵律规划判断"含数字分句"与局部语速提升
     * （含小数点的读法如"三十八点五" / 时间"八点零五分"视为小数类）。
     */
    fun normalizeWithNumberSpans(raw: String): NormalizedText {
        val (text, spans) = normalizeInternal(raw, recordSpans = true)
        return NormalizedText(text, spans)
    }

    private fun normalizeInternal(raw: String, recordSpans: Boolean): Pair<String, List<IntRange>> {
        if (raw.isBlank()) return "" to emptyList()
        val sb = StringBuilder(raw.length)
        for (ch in raw) {
            sb.append(
                when (ch) {
                    in '０'..'９' -> ('0'.code + (ch.code - '０'.code)).toChar()
                    in 'Ａ'..'Ｚ' -> ('A'.code + (ch.code - 'Ａ'.code)).toChar()
                    in 'ａ'..'ｚ' -> ('a'.code + (ch.code - 'ａ'.code)).toChar()
                    else -> ch
                }
            )
        }
        var text = sb.toString()
        val wrap: (String) -> String = if (recordSpans) { s -> "$SPAN_START$s$SPAN_END" } else { s -> s }

        text = FULL_DATE_REGEX.replace(text) { m ->
            val y = readDigits(m.groupValues[1])
            val mon = readCardinal(m.groupValues[2])
            val day = readCardinal(m.groupValues[3])
            wrap("${y}年${mon}月${day}日")
        }

        text = YEAR_REGEX.replace(text) { m ->
            wrap("${readDigits(m.groupValues[1])}年")
        }

        text = TIME_REGEX.replace(text) { m ->
            val hh = readCardinal(m.groupValues[1])
            val mmRaw = m.groupValues[2]
            wrap(
                when {
                    mmRaw == "00" -> "${hh}点"
                    mmRaw.startsWith("0") -> "${hh}点零${readCardinal(mmRaw.substring(1))}分"
                    else -> "${hh}点${readCardinal(mmRaw)}分"
                }
            )
        }

        text = CELSIUS_REGEX.replace(text) { m ->
            val num = m.groupValues[1]
            val neg = if (num.startsWith("-")) "零下" else ""
            val abs = num.removePrefix("-")
            val parts = abs.split('.')
            val spoken = if (parts.size == 2) {
                "${readCardinal(parts[0])}点${readDigits(parts[1])}"
            } else {
                readCardinal(parts[0])
            }
            wrap("${neg}${spoken}摄氏度")
        }

        text = PERCENT_REGEX.replace(text) { m ->
            val num = m.groupValues[1]
            val neg = if (num.startsWith("-")) "负" else ""
            val abs = num.removePrefix("-")
            val parts = abs.split('.')
            val spoken = if (parts.size == 2) {
                "${readCardinal(parts[0])}点${readDigits(parts[1])}"
            } else {
                readCardinal(parts[0])
            }
            wrap("百分之$neg$spoken")
        }

        text = SPEED_REGEX.replace(text) { m ->
            val abs = m.groupValues[1]
            val parts = abs.split('.')
            val spoken = if (parts.size == 2) {
                "${readCardinal(parts[0])}点${readDigits(parts[1])}"
            } else {
                readCardinal(parts[0])
            }
            wrap("${spoken}倍")
        }

        text = CHAPTER_REGEX.replace(text) { m ->
            val n = readCardinal(m.groupValues[1])
            wrap("第$n${m.groupValues[2]}")
        }

        text = DECIMAL_REGEX.replace(text) { m ->
            val neg = if (m.groupValues[1] == "-") "负" else ""
            wrap("$neg${readCardinal(m.groupValues[2])}点${readDigits(m.groupValues[3])}")
        }

        text = INTEGER_REGEX.replace(text) { m ->
            val neg = if (m.groupValues[1] == "-") "负" else ""
            val digits = m.groupValues[2]
            val reading = if (digits.length >= 2 && digits.startsWith("0") || digits.length > 8) {
                readDigits(digits)
            } else {
                readCardinal(digits)
            }
            wrap("$neg$reading")
        }

        val punctuated = replacePunctuations(text)
        if (!recordSpans) return punctuated to emptyList()

        // 去掉区间标记并记录各数字读法在规范化文本中的位置
        val clean = StringBuilder(punctuated.length)
        val spans = ArrayList<IntRange>()
        var spanStart = -1
        for (ch in punctuated) {
            when (ch) {
                SPAN_START -> spanStart = clean.length
                SPAN_END -> {
                    if (spanStart >= 0 && clean.length > spanStart) {
                        spans.add(spanStart until clean.length)
                    }
                    spanStart = -1
                }
                else -> clean.append(ch)
            }
        }
        return clean.toString() to spans
    }

    fun replacePunctuations(text: String): String {
        val out = StringBuilder(text.length)
        var i = 0
        while (i < text.length) {
            when (val ch = text[i]) {
                '，', '、', '：', ':' -> out.append(',')
                '；' -> out.append(';')
                '。' -> out.append('.')
                '？' -> out.append('?')
                '！' -> out.append('!')
                '…' -> {
                    while (i + 1 < text.length && text[i + 1] == '…') i++
                    out.append("...")
                }
                '—' -> {
                    while (i + 1 < text.length && text[i + 1] == '—') i++
                    out.append(',')
                }
                '「', '」', '『', '』', '《', '》', '【', '】', '（', '）', '(', ')', '“', '”', '"' -> {
                    // 括号和引号忽略以免出现多余怪音
                }
                else -> out.append(ch)
            }
            i++
        }
        return out.toString()
    }

    fun readDigits(digits: String): String {
        val out = StringBuilder(digits.length)
        for (ch in digits) {
            val d = ch - '0'
            out.append(if (d in 0..9) DIGITS[d] else ch)
        }
        return out.toString()
    }

    fun readCardinal(rawDigits: String): String {
        val digits = rawDigits.trimStart('0')
        if (digits.isEmpty()) return "零"
        if (digits.length > 16) return readDigits(digits)
        val n = digits.toLongOrNull() ?: return readDigits(digits)
        if (n == 0L) return "零"

        val groups = ArrayList<Int>()
        var rem = n
        while (rem > 0) {
            groups.add((rem % 10000L).toInt())
            rem /= 10000L
        }

        val sb = StringBuilder()
        var needZero = false
        for (gIdx in groups.indices.reversed()) {
            val gVal = groups[gIdx]
            if (gVal == 0) {
                needZero = sb.isNotEmpty()
                continue
            }
            if (needZero || (gVal < 1000 && sb.isNotEmpty())) {
                sb.append('零')
            }
            val groupStr = readSectionUnder10000(gVal, isLeading = sb.isEmpty())
            sb.append(groupStr)
            sb.append(BIG_UNITS.getOrElse(gIdx) { "" })
            needZero = false
        }
        return sb.toString()
    }

    private fun readSectionUnder10000(value: Int, isLeading: Boolean): String {
        val sb = StringBuilder()
        var v = value
        var unitIdx = 0
        var zeroFlag = true
        while (v > 0) {
            val d = v % 10
            if (d == 0) {
                if (!zeroFlag) {
                    zeroFlag = true
                    sb.insert(0, '零')
                }
            } else {
                zeroFlag = false
                if (!(unitIdx == 1 && d == 1 && v == 1 && isLeading)) {
                    sb.insert(0, UNITS[unitIdx]).insert(0, DIGITS[d])
                } else {
                    sb.insert(0, UNITS[unitIdx])
                }
            }
            unitIdx++
            v /= 10
        }
        return sb.toString()
    }

    fun splitIntoSentences(
        normalized: String,
        minWords: Int = 5,
        maxWords: Int = 20,
        firstClauseMinWords: Int = minWords,
    ): List<String> {
        val strongEndSet = setOf('.', '!', '?', ';')
        val weakPauseSet = setOf(',', ':')
        val punctSet = strongEndSet + weakPauseSet
        val raw = ArrayList<Pair<String, Boolean>>() // piece to isStrongBreak
        val sb = StringBuilder()
        var idx = 0
        while (idx < normalized.length) {
            val ch = normalized[idx]
            sb.append(ch)
            if (ch == '.') {
                // 连续省略号 "..." 作为整体停顿符，不在点号中间强断句
                var dots = 1
                while (idx + 1 < normalized.length && normalized[idx + 1] == '.') {
                    idx++
                    sb.append('.')
                    dots++
                }
                val part = sb.toString().trim()
                if (part.isNotEmpty()) raw.add(part to (dots == 1))
                sb.setLength(0)
            } else if (ch in punctSet) {
                val part = sb.toString().trim()
                if (part.isNotEmpty()) raw.add(part to (ch in strongEndSet))
                sb.setLength(0)
            }
            idx++
        }
        val tail = sb.toString().trim()
        if (tail.isNotEmpty()) raw.add(tail to true)
        if (raw.isEmpty()) return emptyList()

        // 按句末强标点保持自然语气收尾；仅当弱停顿累计达到最小词数时才切分长从句
        val merged = ArrayList<String>()
        val buf = StringBuilder()
        for ((s, isStrong) in raw) {
            buf.append(s)
            val currentWords = countWords(buf.toString())
            val targetMin = if (merged.isEmpty()) firstClauseMinWords else minWords
            val shouldSplit = if (isStrong) {
                currentWords >= 2
            } else {
                currentWords >= targetMin
            }
            if (shouldSplit) {
                merged.add(buf.toString().trim())
                buf.setLength(0)
            }
        }
        if (buf.isNotEmpty()) {
            if (merged.isNotEmpty()) {
                merged[merged.lastIndex] = (merged.last() + buf.toString()).trim()
            } else {
                merged.add(buf.toString().trim())
            }
        }

        // 拆分过长句
        val result = ArrayList<String>()
        for (s in merged) {
            if (countWords(s) <= maxWords) {
                result.add(s)
            } else {
                result.addAll(splitLongByWords(s, maxWords))
            }
        }
        return result.filter { it.any { c -> c !in punctSet && !c.isWhitespace() } }
    }

    private fun countWords(text: String): Int {
        var count = 0
        var inAscii = false
        for (ch in text) {
            when {
                isCjk(ch) -> {
                    if (inAscii) { count++; inAscii = false }
                    count++
                }
                ch.isLetterOrDigit() -> inAscii = true
                else -> if (inAscii) { count++; inAscii = false }
            }
        }
        if (inAscii) count++
        return count
    }

    private fun splitLongByWords(text: String, maxWords: Int): List<String> {
        val out = ArrayList<String>()
        val sb = StringBuilder()
        var words = 0
        var inAscii = false
        for (ch in text) {
            sb.append(ch)
            when {
                isCjk(ch) -> {
                    if (inAscii) { words++; inAscii = false }
                    words++
                }
                ch.isLetterOrDigit() -> inAscii = true
                else -> if (inAscii) { words++; inAscii = false }
            }
            if (words >= maxWords && (isCjk(ch) || ch.isWhitespace() || ch in setOf(',', '.', '!', '?', ';'))) {
                val piece = sb.toString().trim()
                if (piece.isNotEmpty()) out.add(piece)
                sb.setLength(0)
                words = 0
                inAscii = false
            }
        }
        val tail = sb.toString().trim()
        if (tail.isNotEmpty()) out.add(tail)
        return out
    }

    fun isCjk(c: Char): Boolean {
        val cp = c.code
        return (cp in 0x4E00..0x9FFF) ||
            (cp in 0x3400..0x4DBF) ||
            (cp in 0xF900..0xFAFF)
    }
}
