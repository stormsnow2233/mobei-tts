package com.storm.mobei.tts.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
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
