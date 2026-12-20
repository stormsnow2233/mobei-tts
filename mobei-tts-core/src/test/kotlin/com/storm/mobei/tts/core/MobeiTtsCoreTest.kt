package com.storm.mobei.tts.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class MobeiTtsCoreTest {

    @Test
    fun normalizesChineseNovelsNumbersAndPunctuation() {
        val raw = "2026年12月15日 08:05，第128章《拾卷》室外38.5℃，完成度98.5%，1.25x倍速“开始吧”……"
        val norm = MobeiTextNormalizer.normalizeForKokoro(raw)
        assertTrue(norm.contains("二零二六年十二月十五日"))
        assertTrue(norm.contains("八点零五分"))
        assertTrue(norm.contains("第一百二十八章"))
        assertTrue(norm.contains("三十八点五摄氏度"))
        assertTrue(norm.contains("百分之九十八点五"))
        assertTrue(norm.contains("一点二五倍"))
    }

    @Test
    fun splitsStrongSentencesPreservesNaturalCommas() {
        val prose = MobeiTextNormalizer.normalizeForKokoro("她微微一怔，抬头看向窗外，雪花正悄无声息地飘落下来。")
        val coherent = MobeiTextNormalizer.splitIntoSentences(prose, minWords = 20, maxWords = 46, firstClauseMinWords = 20)
        assertEquals(1, coherent.size)

        val multi = MobeiTextNormalizer.normalizeForKokoro("第一句结束了！第二句开始了。")
        val split = MobeiTextNormalizer.splitIntoSentences(multi, minWords = 20, maxWords = 46, firstClauseMinWords = 20)
        assertEquals(2, split.size)
    }

    @Test
    fun splitsDialogueRolesAndExpressiveTiming() {
        val segs = MobeiRoleSplitter.splitByRules(
            listOf(
                "少年轻声问道：“你准备好了吗？”",
                "少女深吸一口气：“嗯……我们走吧！”",
            )
        )
        assertTrue(segs.size >= 4)
        assertTrue(segs.any { it.gender == "M" })
        assertTrue(segs.any { it.gender == "F" })
        assertEquals(2, segs.count { it.isParagraphEnd })

        val ellipsisSeg = DialogueSegment("F", "他停了一下……", isParagraphEnd = true)
        val excitedSeg = DialogueSegment("M", "太好了！", isParagraphEnd = false)
        assertTrue(MobeiTtsEngine.expressiveSpeed(1.0f, ellipsisSeg) < 1.0f)
        assertTrue(MobeiTtsEngine.expressiveSpeed(1.0f, excitedSeg) > 1.0f)
        assertTrue(MobeiTtsEngine.recommendedPauseMs(ellipsisSeg, excitedSeg, 1.0f) >= 340)
    }

    @Test
    fun dspSoftKneeLimiterAndBufferAlignment() {
        val sr = 22050
        val raw = FloatArray(sr / 2) { i ->
            (1.15 * sin(2.0 * PI * 220.0 * i / sr)).toFloat()
        }
        val pcm = MobeiTtsEngine.postProcessToPcm16(raw, sr)
        assertTrue(pcm.isNotEmpty())
        var maxJump = 0
        for (i in 1 until pcm.size) {
            val d = abs(pcm[i] - pcm[i - 1])
            if (d > maxJump) maxJump = d
        }
        assertTrue("连续软膝限幅器不能有瞬态尖峰: maxJump=$maxJump", maxJump < 3000)

        val wav = MobeiTtsEngine.encodeWavBytes(pcm, sr)
        assertEquals('R'.code.toByte(), wav[0])
        assertEquals('I'.code.toByte(), wav[1])
        assertEquals('F'.code.toByte(), wav[2])
        assertEquals('F'.code.toByte(), wav[3])

        val buf22k = MobeiTtsEngine.computePcm16MonoBufferBytes(22050, 1764)
        assertEquals(0, buf22k % 4)
        assertTrue(buf22k >= 22052)
    }

    @Test
    fun resolvesChineseContextualPolyphonesWithMinimalSyntheticLexicon() {
        val dir = Files.createTempDirectory("mobei_core_lex_test").toFile()
        try {
            val tok = File(dir, "tokens.txt").apply {
                writeText(
                    buildString {
                        append("_ 0\n^ 1\n$ 2\n")
                        append("Ø 3\np 5\nf 7\nd 8\nl 11\ng 12\nk 13\nx 17\nch 19\nz 22\ny 25\nw 26\n")
                        append("a 27\no 28\ne 29\nei 31\nao 32\nou 33\nan 34\neng 37\ni 39\nian 44\nu 49\nuai 52\nuan 54\n")
                        append("1 64\n2 65\n3 66\n4 67\n5 68\n. 69\n! 71\n, 72\n")
                    }
                )
            }
            val lexFile = File(dir, "lexicon.txt").apply {
                writeText(
                    """
                    冷 l eng 3 _
                    地 d i 4 _
                    原 y uan 2 _
                    我 w o 3 _
                    得 d e 2 _
                    先 x ian 1 _
                    走 z ou 3 _
                    了 l e 5 _
                    跑 p ao 3 _
                    飞 f ei 1 _
                    快 k uai 4 _
                    传 zh uan 4 _
                    出 ch u 1 _
                    """.trimIndent()
                )
            }
            val lex = MobeiLexicon.load(tok, lexFile, isPiper = true, groupPadZero = true)
            val lengIds = lex.tokenizeToChunks("冷冷地")[0].toList()
            assertEquals("冷冷地 应识别为轻声 de5 (68): $lengIds", 68L, lengIds.last { it in 64L..68L })

            val yuandiIds = lex.tokenizeToChunks("原地")[0].toList()
            assertEquals("原地 应保持名词 dì (67): $yuandiIds", 67L, yuandiIds.last { it in 64L..68L })

            val deiIds = lex.tokenizeToChunks("我得先走")[0].toList()
            assertTrue("我得先走 应识别为 děi [d, ei, 3]: $deiIds", deiIds.windowed(3).any { it == listOf(8L, 31L, 66L) })

            val paoDeIds = lex.tokenizeToChunks("跑得飞快")[0].toList()
            assertTrue("跑得飞快 中的得应读轻声 de5 [d, e, 5]: $paoDeIds", paoDeIds.windowed(3).any { it == listOf(8L, 29L, 68L) })

            val chuanIds = lex.tokenizeToChunks("传出")[0].toList()
            assertTrue("传出 应识别为 chuan2 [ch, uan, 2]: $chuanIds", chuanIds.windowed(3).any { it == listOf(19L, 54L, 65L) })
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun detectsPhraseStyleAndProsodyParameters() {
        // 跳过尾部 pad(0)/eos(2) 后按标点 token 判定：69 句号 / 70 问号 / 71 叹号 / 72 逗号或省略号
        assertEquals(PhraseStyle.STATEMENT, detectChunkStyle(longArrayOf(1, 5, 64, 0, 69, 0, 2), false, false))
        assertEquals(PhraseStyle.QUESTION, detectChunkStyle(longArrayOf(1, 5, 70, 0, 2), false, true))
        assertEquals(PhraseStyle.EXCLAMATION, detectChunkStyle(longArrayOf(1, 5, 71, 0, 2), false, true))
        assertEquals(PhraseStyle.CONTINUATION, detectChunkStyle(longArrayOf(1, 5, 72, 0, 2), false, false))
        assertEquals(PhraseStyle.ELLIPSIS, detectChunkStyle(longArrayOf(1, 5, 72, 0, 2), true, true))
        // 无标点：全文最后一块视作陈述，否则视作未完待续
        assertEquals(PhraseStyle.STATEMENT, detectChunkStyle(longArrayOf(1, 5, 65, 0, 2), false, true))
        assertEquals(PhraseStyle.CONTINUATION, detectChunkStyle(longArrayOf(1, 5, 65, 0, 2), false, false))

        assertTrue(endsWithEllipsis("他停了一下……"))
        assertTrue(endsWithEllipsis("他停了一下...”"))
        assertTrue(endsWithEllipsis("他停了一下..."))
        assertTrue(!endsWithEllipsis("如果明天天气不错，"))
        assertTrue(!endsWithEllipsis("“你真的要走吗？”"))

        assertEquals(185, PhraseStyle.STATEMENT.gapMs)
        assertEquals(230, PhraseStyle.QUESTION.gapMs)
        assertEquals(230, PhraseStyle.EXCLAMATION.gapMs)
        assertEquals(90, PhraseStyle.CONTINUATION.gapMs)
        assertEquals(255, PhraseStyle.ELLIPSIS.gapMs)
        assertTrue(PhraseStyle.QUESTION.speedFactor > 1.0f)
        assertTrue(PhraseStyle.EXCLAMATION.speedFactor > 1.0f)
        assertTrue(PhraseStyle.ELLIPSIS.speedFactor < 1.0f)
        assertEquals(1.10f, PhraseStyle.EXCLAMATION.gainFactor, 1e-6f)
        assertEquals(1.0f, PhraseStyle.QUESTION.gainFactor, 1e-6f)
    }

    @Test
    fun psolaShaperRaisesQuestionTailPitchAndPreservesLevel() {
        val sr = 22050
        val n = (sr * 1.5).toInt()
        val raw = FloatArray(n) { i ->
            val t = i.toDouble() / sr
            val env = minOf(1.0, t / 0.04, (1.5 - t) / 0.04).coerceAtLeast(0.0)
            (env * (0.30 * sin(2.0 * PI * 220.0 * t) + 0.14 * sin(2.0 * PI * 440.0 * t) + 0.07 * sin(2.0 * PI * 660.0 * t))).toFloat()
        }
        val shaped = ProsodyShaper.shape(raw, sr, PhraseStyle.QUESTION)
        assertEquals("PSOLA 不得改变片段长度", raw.size, shaped.size)

        fun rms(a: FloatArray, from: Int, to: Int): Double {
            var s = 0.0
            for (i in from until to) s += a[i].toDouble() * a[i].toDouble()
            return kotlin.math.sqrt(s / (to - from))
        }
        fun f0(a: FloatArray, center: Int, len: Int = 1024): Double {
            val start = (center - len / 2).coerceIn(0, a.size - len)
            val minLag = sr / 480
            val maxLag = sr / 70
            val rs = DoubleArray(maxLag + 1)
            var bestLag = minLag
            var best = -1.0
            for (lag in minLag..maxLag) {
                var num = 0.0
                var d1 = 0.0
                var d2 = 0.0
                for (i in 0 until len - lag) {
                    val u = a[start + i].toDouble()
                    val v = a[start + i + lag].toDouble()
                    num += u * v
                    d1 += u * u
                    d2 += v * v
                }
                val c = num / kotlin.math.sqrt(d1 * d2 + 1e-12)
                rs[lag] = c
                if (c > best) {
                    best = c
                    bestLag = lag
                }
            }
            // 避免取到倍周期：优先取达到主峰 90% 以上的最小局部峰
            for (lag in minLag + 1 until maxLag) {
                if (rs[lag] >= rs[lag - 1] && rs[lag] >= rs[lag + 1] && rs[lag] >= best * 0.90) return sr.toDouble() / lag
            }
            return sr.toDouble() / bestLag
        }

        val f0Early = f0(shaped, (sr * 0.35).toInt())
        val f0Late = f0(shaped, (sr * 1.46).toInt())
        assertEquals("问句前半段应保持原音高", 220.0, f0Early, 12.0)
        assertTrue("问句句尾应温和上扬: early=$f0Early late=$f0Late", f0Late > f0Early * 1.08)
        assertTrue("问句句尾目标约 250Hz (+2.2 半音): late=$f0Late", f0Late in 235.0..275.0)

        val rmsRaw = rms(raw, sr / 5, sr * 13 / 10)
        val rmsShaped = rms(shaped, sr / 5, sr * 13 / 10)
        assertTrue("PSOLA 后整体电平应保持: raw=$rmsRaw shaped=$rmsShaped", abs(20.0 * kotlin.math.log10(rmsShaped / rmsRaw)) < 1.5)

        // 其他目标采样率下也应保持长度且不崩溃
        val sr24 = 24000
        val raw24 = FloatArray(sr24 * 8 / 10) { i ->
            (0.3 * sin(2.0 * PI * 230.0 * i / sr24) + 0.1 * sin(2.0 * PI * 460.0 * i / sr24)).toFloat()
        }
        val shaped24 = ProsodyShaper.shape(raw24, sr24, PhraseStyle.EXCLAMATION)
        assertEquals(raw24.size, shaped24.size)
    }

    @Test
    fun psolaZeroShiftIsNearlyTransparentOnPureTone() {
        // 零音高偏移时 TD-PSOLA 重合成应近似透明：旧版整数标记/整数颗粒在纯正弦上引入约 -32dB 失真（听感发颤/发糙），
        // 新版 low-pass 峰追踪的亚采样标记 + 小数颗粒应把非基频残余压到 -40dB 以下。
        val sr = 22050
        val total = (sr * 1.2).toInt()
        val raw = FloatArray(total) { i ->
            val t = i.toDouble() / sr
            val env = minOf(1.0, t / 0.05, (1.2 - t) / 0.05).coerceAtLeast(0.0)
            (env * 0.35 * sin(2.0 * PI * 220.0 * t)).toFloat()
        }
        val out = ProsodyShaper.shape(raw, sr, PhraseStyle.STATEMENT, curveOverride = { 0.0 })
        assertEquals(raw.size, out.size)

        fun residualDb(x: FloatArray, from: Int, to: Int, freq: Double): Double {
            val len = to - from
            val w = DoubleArray(len) { 0.5 * (1.0 - cos(2.0 * PI * it / (len - 1))) }
            var cc = 0.0
            var ss = 0.0
            var cs = 0.0
            var xc = 0.0
            var xs = 0.0
            var sig = 0.0
            for (i in 0 until len) {
                val ph = 2.0 * PI * freq * (from + i) / sr
                val c = cos(ph)
                val s = sin(ph)
                cc += w[i] * c * c
                ss += w[i] * s * s
                cs += w[i] * c * s
                xc += w[i] * x[from + i] * c
                xs += w[i] * x[from + i] * s
                sig += w[i] * x[from + i] * x[from + i]
            }
            val det = cc * ss - cs * cs + 1e-12
            val a = (ss * xc - cs * xs) / det
            val b = (cc * xs - cs * xc) / det
            var res = 0.0
            for (i in 0 until len) {
                val ph = 2.0 * PI * freq * (from + i) / sr
                val d = x[from + i] - (a * cos(ph) + b * sin(ph))
                res += w[i] * d * d
            }
            return 10.0 * kotlin.math.log10(res / (sig + 1e-12) + 1e-12)
        }

        val rawDb = residualDb(raw, sr * 3 / 10, sr * 45 / 100, 220.0)
        val outDb = residualDb(out, sr * 3 / 10, sr * 45 / 100, 220.0)
        assertTrue("基准纯正弦残余应极小: $rawDb dB", rawDb < -80.0)
        assertTrue("零偏移 PSOLA 应近似透明（残余 < -40dB）: $outDb dB", outDb < -40.0)
    }

    @Test
    fun suxinExclamationGainIsAppliedAfterNormalization() {
        val sr = 22050
        val raw = FloatArray(sr) { i -> (0.18 * sin(2.0 * PI * 230.0 * i / sr) + 0.08 * sin(2.0 * PI * 460.0 * i / sr)).toFloat() }
        val stmt = MobeiTtsEngine.postProcessToPcm16(raw, sr, MobeiTtsEngine.Companion.ToneProfile.SUXIN_SOFT_AIR, PhraseStyle.STATEMENT)
        val excl = MobeiTtsEngine.postProcessToPcm16(raw, sr, MobeiTtsEngine.Companion.ToneProfile.SUXIN_SOFT_AIR, PhraseStyle.EXCLAMATION)
        fun rms(a: ShortArray): Double {
            var s = 0.0
            for (v in a) s += v.toDouble() * v.toDouble()
            return kotlin.math.sqrt(s / a.size)
        }
        val ratio = rms(excl) / rms(stmt)
        assertTrue("感叹句响度应比陈述句高约 10%: ratio=$ratio", ratio in 1.04..1.16)
    }

    @Test
    fun lufsMatchesBs1770ReferenceTone() {
        for (sr in intArrayOf(48000, 22050)) {
            val n = sr * 2
            val pcm = ShortArray(n) { i ->
                (sin(2.0 * PI * 997.0 * i / sr) * 32767.0).toInt().coerceIn(-32768, 32767).toShort()
            }
            val lufs = MobeiMastering.integratedLufs(pcm, sr)
            assertTrue("997Hz 满幅正弦 LUFS 应约 -3.01（$sr Hz）: $lufs", abs(lufs - (-3.01)) < 0.2)
        }
        assertTrue(MobeiMastering.integratedLufs(ShortArray(2205), 22050).isInfinite())
    }

    @Test
    fun masterWholeClipNormalizesLufsAndLimitsPeak() {
        val sr = 22050
        val n = sr * 3
        val pcm = ShortArray(n) { i ->
            (0.06 * sin(2.0 * PI * 220.0 * i / sr) * 32767.0).toInt().toShort()
        }
        val mastered = MobeiMastering.masterWholeClip(pcm, sr)
        assertEquals(n, mastered.size)
        assertTrue("母带后应与原始内容不同（响度被归一到 -16 LUFS）", !mastered.contentEquals(pcm))
        val lufs = MobeiMastering.integratedLufs(mastered, sr)
        assertTrue("整段母带响度应约 -16 LUFS: $lufs", abs(lufs - MobeiMastering.TARGET_LUFS) < 0.5)
        var peak = 0
        for (s in mastered) {
            val a = abs(s.toInt())
            if (a > peak) peak = a
        }
        assertTrue("峰值应被限制在安全上限内: peak=$peak", peak <= 32752)

        val silent = ShortArray(sr)
        assertTrue(MobeiMastering.masterWholeClip(silent, sr).contentEquals(silent))
    }

    @Test
    fun pinkNoiseIsDeterministicCalibratedAndTilted() {
        val sr = 22050
        val count = sr * 2
        val a = MobeiMastering.pinkNoise(count, sr, seed = 0x1234L)
        val b = MobeiMastering.pinkNoise(count, sr, seed = 0x1234L)
        assertEquals(count, a.size)
        assertTrue("同一 seed 输出应完全一致", a.contentEquals(b))

        var sq = 0.0
        for (v in a) sq += v.toDouble() * v.toDouble()
        val rmsDb = 20.0 * kotlin.math.log10(kotlin.math.sqrt(sq / count))
        assertTrue("粉红噪声 RMS 应精确为 -60 dBFS: $rmsDb", abs(rmsDb - (-60.0)) < 0.05)

        fun bandAvgPower(from: Int, len: Int, freqs: IntArray): Double {
            var sum = 0.0
            for (f in freqs) {
                var re = 0.0
                var im = 0.0
                for (i in 0 until len) {
                    val ph = 2.0 * PI * f * (from + i) / sr
                    re += a[from + i] * cos(ph)
                    im -= a[from + i] * sin(ph)
                }
                sum += (re * re + im * im) / (len.toDouble() * len)
            }
            return sum / freqs.size
        }
        val start = sr / 4
        val len = 8192
        val low = bandAvgPower(start, len, intArrayOf(150, 200, 250, 300, 350, 400, 450, 500))
        val high = bandAvgPower(start, len, intArrayOf(3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000))
        assertTrue("粉红噪声低频能量应远高于高频: low=$low high=$high", low > high * 4.0)
    }

    @Test
    fun normalizeWithNumberSpansRecordsNumberReadings() {
        val raw = "2026年12月15日 08:05，第128章《拾卷》室外38.5℃，完成度98.5%。"
        val norm = MobeiTextNormalizer.normalizeWithNumberSpans(raw)
        assertEquals(MobeiTextNormalizer.normalizeForKokoro(raw), norm.text)
        assertTrue("规范化文本不应残留区间标记", norm.text.none { it == '\uE000' || it == '\uE001' })
        assertEquals(5, norm.numberSpans.size)
        val spans = norm.numberSpans.map { norm.text.substring(it.first, it.last + 1) }
        assertTrue("日期读法应为二零二六年十二月十五日: $spans", spans[0].contains("年") && spans[0].endsWith("日"))
        assertTrue("时间读法应含点: $spans", spans[1].contains("点"))
        assertTrue("章节读法应为第一百二十八章: $spans", spans[2] == "第一百二十八章")
        assertTrue("温度小数读法应含点: $spans", spans[3].contains("点"))
        assertTrue("百分比应含点: $spans", spans[4].startsWith("百分之") && spans[4].contains("点"))
        for (span in norm.numberSpans) {
            assertTrue(span.first >= 0 && span.last < norm.text.length)
        }
    }

    @Test
    fun planSpeechUnitsBoostsNumberClausesAndMicroSplitsLongClauses() {
        val dir = Files.createTempDirectory("mobei_core_plan_test").toFile()
        try {
            val tok = File(dir, "tokens.txt").apply {
                writeText(
                    buildString {
                        append("_ 0\n^ 1\n$ 2\n")
                        append("Ø 3\np 5\nf 7\nd 8\nl 11\ng 12\nk 13\nx 17\nch 19\nz 22\ny 25\nw 26\n")
                        append("a 27\no 28\ne 29\nei 31\nao 32\nou 33\nan 34\neng 37\ni 39\nian 44\nu 49\nuai 52\nuan 54\n")
                        append("1 64\n2 65\n3 66\n4 67\n5 68\n. 69\n! 71\n, 72\n")
                        append("sh 18\nj 20\nie 36\n")
                    }
                )
            }
            val lexFile = File(dir, "lexicon.txt").apply {
                writeText(
                    """
                    世 sh i 4 _
                    界 j ie 4 _
                    """.trimIndent()
                )
            }
            val lex = MobeiLexicon.load(tok, lexFile, isPiper = true, groupPadZero = true)

            // 含小数/温度的数字分句单独成单元并加速 1.08；相邻普通分句仍合并为一个单元
            val decimal = lex.planSpeechUnits("今天室外38.5℃，真热，我们决定去河边走走。")
            assertEquals(2, decimal.size)
            assertTrue("含小数的数字分句应保持原文: ${decimal[0].text}", decimal[0].text.contains("38.5℃"))
            assertEquals(1.08f, decimal[0].numberSpeedBoost, 1e-6f)
            assertEquals("真热，我们决定去河边走走。", decimal[1].text)
            assertEquals(1.0f, decimal[1].numberSpeedBoost, 1e-6f)

            // 纯整数数字分句加速 1.04
            val integer = lex.planSpeechUnits("当时他只有3岁，大家都笑了。")
            assertEquals(2, integer.size)
            assertEquals(1.04f, integer[0].numberSpeedBoost, 1e-6f)
            assertEquals("大家都笑了。", integer[1].text)

            // 无数字、无超长分句：保持原文单单元，与旧链路行为完全一致
            val shortText = "她微微一怔，抬头看向窗外，雪花正悄无声息地飘落下来。"
            val single = lex.planSpeechUnits(shortText)
            assertEquals(1, single.size)
            assertEquals(shortText, single[0].text)
            assertEquals(1.0f, single[0].numberSpeedBoost, 1e-6f)
            assertEquals("超过 10 词的长句不应追加短句 length_scale", 0f, single[0].shortSentenceLengthAdd, 1e-6f)

            // 短句从容收尾：整段 ≤10 词追加 +0.04 length_scale（1.04 → 1.08）
            val shortSentence = lex.planSpeechUnits("你好，我是深度求索。")
            assertEquals(1, shortSentence.size)
            assertEquals("你好，我是深度求索。", shortSentence[0].text)
            assertEquals(MobeiLexicon.SHORT_SENTENCE_LENGTH_ADD, shortSentence[0].shortSentenceLengthAdd, 1e-6f)
            // 含数字分句的短句：所有单元共享同一短句追加量
            val shortWithNumber = lex.planSpeechUnits("今天38.5℃。")
            assertTrue(shortWithNumber.isNotEmpty())
            for (unit in shortWithNumber) {
                assertEquals(MobeiLexicon.SHORT_SENTENCE_LENGTH_ADD, unit.shortSentenceLengthAdd, 1e-6f)
            }

            // 超长无标点分句：平衡微停顿拆分，非末段补逗号，且不切断词典词"世界"
            val longText = "她推开门看见院子里的雪已经积得很厚便转身回到屋里把炉火生得更旺一些然后坐在窗边静静地看着外面的世界出神"
            val split = lex.planSpeechUnits(longText)
            assertTrue("超长无标点分句应被拆分为多个单元: ${split.size}", split.size >= 2)
            for (i in 0 until split.size - 1) {
                assertTrue("非末段应补逗号: ${split[i].text}", split[i].text.endsWith(","))
                assertEquals(1.0f, split[i].numberSpeedBoost, 1e-6f)
            }
            assertTrue(split.last().text.endsWith("出神"))
            assertEquals(1.0f, split.last().numberSpeedBoost, 1e-6f)
            val joined = split.joinToString("") { it.text }
            assertEquals("拆分只应增加分隔逗号", longText, joined.replace(",", ""))
            val shiUnit = split.indexOfFirst { it.text.contains("世") }
            val jieUnit = split.indexOfFirst { it.text.contains("界") }
            assertTrue("词典词'世界'不应被断开: $shiUnit vs $jieUnit", shiUnit >= 0 && shiUnit == jieUnit)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun suxinAppliesGentleHighShelfAndBypassesPsolaByDefault() {
        val sr = 22050
        val n = (sr * 1.5).toInt()
        // 220 Hz 低频 + 6 kHz 泛音：验证 4.5 kHz 宽带缓坡高架只抬升高频空气感、基本不动中低频
        val raw = FloatArray(n) { i ->
            val t = i.toDouble() / sr
            val env = minOf(1.0, t / 0.04, (1.5 - t) / 0.04).coerceAtLeast(0.0)
            (env * (0.24 * sin(2.0 * PI * 220.0 * t) + 0.10 * sin(2.0 * PI * 6000.0 * t))).toFloat()
        }
        fun toneDb(pcm: ShortArray, from: Int, to: Int, freq: Double): Double {
            var c = 0.0
            var s = 0.0
            for (i in from until to) {
                val ph = 2.0 * PI * freq * i / sr
                val v = pcm[i] / 32768.0
                c += v * cos(ph)
                s += v * sin(ph)
            }
            val amp = 2.0 * kotlin.math.sqrt(c * c + s * s) / (to - from)
            return 20.0 * kotlin.math.log10(amp + 1e-12)
        }
        val oldProp = System.getProperty("mobei.prosody.psola")
        try {
            // 默认（未设置或 false）：苏心链路保留轻量高架空气感补偿、旁路 TD-PSOLA
            System.setProperty("mobei.prosody.psola", "false")
            val suxin = MobeiTtsEngine.postProcessToPcm16(
                raw, sr, MobeiTtsEngine.Companion.ToneProfile.SUXIN_SOFT_AIR, PhraseStyle.QUESTION
            )
            val neutral = MobeiTtsEngine.postProcessToPcm16(
                raw, sr, MobeiTtsEngine.Companion.ToneProfile.NEUTRAL, PhraseStyle.QUESTION
            )
            assertTrue("苏心默认链路应应用宽带高架补偿（不再与 NEUTRAL 逐样本一致）", !suxin.contentEquals(neutral))
            val from = sr / 2
            val to = sr
            val lowDelta = toneDb(suxin, from, to, 220.0) - toneDb(neutral, from, to, 220.0)
            val highDelta = toneDb(suxin, from, to, 6000.0) - toneDb(neutral, from, to, 6000.0)
            assertTrue("220 Hz 中低频应基本不受高架影响: $lowDelta dB", abs(lowDelta) < 0.3)
            assertTrue("6 kHz 泛音应被温和抬升约 +0.8 dB: $highDelta dB", highDelta in 0.5..1.5)
            assertTrue("高频相对低频应保持轻度通透: ${highDelta - lowDelta} dB", highDelta - lowDelta > 0.5)

            // 显式打开 A/B 开关后，PSOLA 仍能抬升问句句尾
            System.setProperty("mobei.prosody.psola", "true")
            val shaped = MobeiTtsEngine.postProcessToPcm16(
                raw, sr, MobeiTtsEngine.Companion.ToneProfile.SUXIN_SOFT_AIR, PhraseStyle.QUESTION
            )
            assertTrue("A/B 开关打开后 PSOLA 应改变输出", !shaped.contentEquals(suxin))
        } finally {
            if (oldProp == null) System.clearProperty("mobei.prosody.psola") else System.setProperty("mobei.prosody.psola", oldProp)
        }
    }

    @Test
    fun postProcessUsesLongCosineFadeOutOnChunkTail() {
        val sr = 22050
        val n = (sr * 0.6).toInt()
        val raw = FloatArray(n) { i -> (0.30 * sin(2.0 * PI * 440.0 * i / sr)).toFloat() }
        val out = MobeiTtsEngine.postProcessToPcm16(
            raw, sr, MobeiTtsEngine.Companion.ToneProfile.NEUTRAL, PhraseStyle.STATEMENT
        )
        assertTrue("输出长度应接近原始长度: ${out.size} vs $n", out.size > n - sr / 20)
        fun rms(from: Int, to: Int): Double {
            var s = 0.0
            for (i in from until to) s += out[i].toDouble() * out[i].toDouble()
            return kotlin.math.sqrt(s / (to - from))
        }
        val steady = rms(out.size / 3, out.size / 3 + sr / 20)
        val fadeOutSamples = (sr * MobeiTtsEngine.CHUNK_FADE_OUT_SEC).toInt()
        assertTrue("句尾淡出时长应落在 15–30 ms 区间", fadeOutSamples in (sr * 15 / 1000)..(sr * 30 / 1000))
        // 淡出中点（距末尾约 12 ms）余弦增益应约 0.5（-6 dB）；旧版 8 ms 淡出在此处仍接近 1.0
        val half = fadeOutSamples / 2
        val midFrom = out.size - 1 - half - sr / 500
        val midTo = out.size - 1 - half + sr / 500
        val midRatio = rms(midFrom, midTo) / steady
        assertTrue("24 ms 余弦淡出中点增益应约 0.5: $midRatio", midRatio in 0.38..0.62)
        // 末尾 2 ms 应已衰减到极低，且末样本平滑归零
        val tailRatio = rms(out.size - sr / 500, out.size) / steady
        assertTrue("末尾 2 ms 应接近静音: $tailRatio", tailRatio < 0.05)
        assertTrue("末样本应平滑归零: ${out.last()}", abs(out.last().toInt()) <= 1)
    }

    @Test
    fun synthesizesRealSuxinModelWhenAvailable() {
        val suxinDir = File("/tmp/tts_probe/suxin")
        assumeTrue(
            File(suxinDir, "zh_en-suxin-light.int8-excldec.onnx").exists() &&
                File(suxinDir, "lexicon.txt").exists()
        )
        MobeiTtsEngine.open(suxinDir, threads = 2).use { eng ->
            val res = eng.synthesizePcm16("夜色渐深，她轻轻叹了口气，转身走进小屋。")
            assertTrue(res.samples.size > 8000)
            assertEquals(22050, res.sampleRate)
        }
    }
}
