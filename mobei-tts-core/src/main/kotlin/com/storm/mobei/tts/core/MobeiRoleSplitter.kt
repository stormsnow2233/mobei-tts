package com.storm.mobei.tts.core

data class DialogueSegment(
    val gender: String, // "N" 旁白, "M" 男声, "F" 女声
    val text: String,
    val isParagraphEnd: Boolean = false,
)

/**
 * 小说文本本地规则拆句器（纯离线，按中文引号拆分旁白/对话并按句断句，结合上下文人称/称谓判断男女）。
 */
object MobeiRoleSplitter {

    private val quoteRegex = Regex("""“([^”\n]+)”|「([^」\n]+)」|『([^』\n]+)』|"([^"\n]+)"""")
    private val sentenceEndChars = setOf('。', '！', '？', '!', '?', '；', ';')
    private val trailingPunctChars = setOf('”', '」', '』', '"', '’', '）', ')', '》', '】', '…', '！', '？', '!', '?')
    private val maleHints = listOf(
        "他", "少年", "男子", "男子汉", "男人", "大汉", "老者", "老人", "青年", "公子",
        "师兄", "师弟", "师父", "师尊", "哥哥", "弟弟", "父亲", "爸爸", "爷爷",
        "伯父", "叔叔", "将军", "皇上", "陛下", "王爷", "少爷", "小子", "壮汉",
    )
    private val femaleHints = listOf(
        "她", "少女", "女子", "女人", "姑娘", "女孩", "小姐", "仙子", "美人",
        "师姐", "师妹", "姐姐", "妹妹", "母亲", "妈妈", "奶奶", "阿姨", "姑姑",
        "夫人", "皇后", "公主", "王妃", "丫鬟", "闺蜜", "女帝", "师娘",
    )

    fun splitByRules(paragraphs: List<String>): List<DialogueSegment> {
        val out = ArrayList<DialogueSegment>()
        var lastDialogueGender = "N"
        val recentNarration = StringBuilder()
        var consecutivePureDialogues = 0

        fun appendNarration(part: String) {
            val trimmed = part.trim()
            if (trimmed.isBlank()) return
            if (recentNarration.isNotEmpty()) recentNarration.append('\n')
            recentNarration.append(trimmed)
            if (recentNarration.length > 160) {
                recentNarration.delete(0, recentNarration.length - 160)
            }
        }

        for (rawPara in paragraphs) {
            val para = rawPara.trim()
            if (para.isBlank()) continue
            val paraStartIdx = out.size
            val matches = quoteRegex.findAll(para).toList()
            if (matches.isEmpty()) {
                consecutivePureDialogues = 0
                appendNarration(para)
                splitSentences(para).forEach { s ->
                    out.add(DialogueSegment("N", s))
                }
                if (out.size > paraStartIdx) {
                    out[out.lastIndex] = out.last().copy(isParagraphEnd = true)
                }
                continue
            }
            val isPureDialoguePara = matches.size == 1 &&
                para.substring(0, matches[0].range.first).isBlank() &&
                para.substring(matches[0].range.last + 1).all {
                    it.isWhitespace() || it in trailingPunctChars || it == '。' || it == '，'
                }

            var cursor = 0
            for (m in matches) {
                if (m.range.first > cursor) {
                    val narr = para.substring(cursor, m.range.first).trim()
                    if (narr.isNotBlank() && narr.any { it.isLetterOrDigit() }) {
                        appendNarration(narr)
                        consecutivePureDialogues = 0
                        splitSentences(narr).forEach { s ->
                            out.add(DialogueSegment("N", s))
                        }
                    }
                }
                val quoteText = (1..4).firstNotNullOfOrNull { idx ->
                    m.groupValues[idx].takeIf { it.isNotEmpty() }
                }?.trim().orEmpty()
                if (quoteText.isNotBlank()) {
                    val beforeCtx = para.substring(maxOf(0, m.range.first - 16), m.range.first)
                    val afterCtx = para.substring(
                        minOf(para.length, m.range.last + 1),
                        minOf(para.length, m.range.last + 18)
                    )
                    val ctx = beforeCtx + " " + afterCtx
                    val explicit = inferGenderFromContext(ctx)
                    val gender = when {
                        explicit != null -> {
                            consecutivePureDialogues = 0
                            explicit
                        }
                        isPureDialoguePara && consecutivePureDialogues > 0 -> {
                            consecutivePureDialogues++
                            when (lastDialogueGender) {
                                "M" -> "F"
                                "F" -> "M"
                                else -> "F"
                            }
                        }
                        isPureDialoguePara -> {
                            consecutivePureDialogues = 1
                            inferGenderFromNarration(recentNarration.toString())
                                ?: if (lastDialogueGender != "N") {
                                    if (lastDialogueGender == "M") "F" else "M"
                                } else "N"
                        }
                        else -> {
                            consecutivePureDialogues = 0
                            if (lastDialogueGender != "N") lastDialogueGender else "N"
                        }
                    }
                    lastDialogueGender = gender
                    splitSentences(quoteText).forEach { s ->
                        out.add(DialogueSegment(gender, s))
                    }
                }
                cursor = m.range.last + 1
            }
            if (cursor < para.length) {
                val tail = para.substring(cursor).trim()
                if (tail.isNotBlank() && tail.any { it.isLetterOrDigit() }) {
                    appendNarration(tail)
                    consecutivePureDialogues = 0
                    splitSentences(tail).forEach { s ->
                        out.add(DialogueSegment("N", s))
                    }
                }
            }
            if (out.size > paraStartIdx) {
                out[out.lastIndex] = out.last().copy(isParagraphEnd = true)
            }
        }
        return cleanTinyFragments(out)
    }

    private fun inferGenderFromNarration(narration: String): String? {
        if (narration.isBlank()) return null
        val tail = narration.takeLast(80)
        val lastMaleIdx = maleHints.maxOfOrNull { tail.lastIndexOf(it) } ?: -1
        val lastFemaleIdx = femaleHints.maxOfOrNull { tail.lastIndexOf(it) } ?: -1
        val lastSelfIdx = tail.lastIndexOf('我')
        // 第一人称“我”与“她”同框且最近主语是“我”时，优先判定为男声开口
        if (lastSelfIdx > lastFemaleIdx && lastSelfIdx >= 0 && (tail.contains("她") || femaleHints.any { tail.contains(it) })) {
            return "M"
        }
        return when {
            lastFemaleIdx > lastMaleIdx && lastFemaleIdx >= 0 -> "F"
            lastMaleIdx > lastFemaleIdx && lastMaleIdx >= 0 -> "M"
            else -> inferGenderFromContext(tail)
        }
    }

    private fun splitSentences(text: String): List<String> {
        val clean = text.trim()
        if (clean.isEmpty()) return emptyList()
        val out = ArrayList<String>()
        val sb = StringBuilder()
        var i = 0
        while (i < clean.length) {
            val ch = clean[i]
            sb.append(ch)
            val isEnd = ch in sentenceEndChars ||
                (ch == '…' && (i + 1 >= clean.length || clean[i + 1] != '…'))
            if (isEnd) {
                while (i + 1 < clean.length && clean[i + 1] in trailingPunctChars) {
                    i++
                    sb.append(clean[i])
                }
                val part = sb.toString().trim()
                if (part.isNotBlank() && part.any { it.isLetterOrDigit() }) {
                    out.add(part)
                }
                sb.setLength(0)
            }
            i++
        }
        val tail = sb.toString().trim()
        if (tail.isNotBlank() && tail.any { it.isLetterOrDigit() }) {
            out.add(tail)
        }
        return out.ifEmpty { if (clean.any { it.isLetterOrDigit() }) listOf(clean) else emptyList() }
    }

    private fun inferGenderFromContext(ctx: String): String? {
        val hasMale = maleHints.any { ctx.contains(it) }
        val hasFemale = femaleHints.any { ctx.contains(it) }
        return when {
            hasFemale && !hasMale -> "F"
            hasMale && !hasFemale -> "M"
            else -> null
        }
    }

    private fun cleanTinyFragments(input: List<DialogueSegment>): List<DialogueSegment> {
        if (input.isEmpty()) return emptyList()
        val out = ArrayList<DialogueSegment>(input.size)
        for (seg in input) {
            val prev = out.lastOrNull()
            // 仅把极短的语气/标点碎屑（<=2字且非独立成句）并入前一句同角色文本，避免按段合并
            if (prev != null && prev.gender == seg.gender && seg.text.length <= 2 && !seg.text.any { it in sentenceEndChars }) {
                out[out.lastIndex] = prev.copy(
                    text = "${prev.text}${seg.text}",
                    isParagraphEnd = prev.isParagraphEnd || seg.isParagraphEnd,
                )
            } else {
                out.add(seg)
            }
        }
        return out
    }
}
