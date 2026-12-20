package com.storm.mobei.demo

import com.storm.mobei.tts.core.MobeiRoleSplitter
import com.storm.mobei.tts.core.MobeiTextNormalizer
import com.storm.mobei.tts.core.MobeiTtsEngine
import kotlinx.coroutines.runBlocking
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 漠北 TTS (Mobei Engine) JVM 命令行示例集：
 *
 * 运行方式：
 *   ./gradlew :examples:jvm-cli-demo:run --args="all /path/to/model_dir ./out"
 *
 * 模式：
 *   - basic     : 栗子1 —— 文本规范化 + 单句合成为 WAV 文件
 *   - streaming : 栗子2 —— 流式分块回调、结巴/省略号自然停顿与首包延迟/RTF测速
 *   - dialogue  : 栗子3 —— 小说长文自动旁白/男女对话角色拆句与整章拼接输出
 *   - bench     : 标准 12 句中文小说语料跑分（冷/热加载、TTFA、RTF、吞吐率并导出 WAV + JSON）
 *   - all       : 依次运行基础 3 个示例
 */
fun main(args: Array<String>) {
    if (args.size < 2) {
        println("用法: mobei-demo <basic|streaming|dialogue|bench|all> <模型目录> [输出目录=./mobei_demo_out]")
        println("模型目录需包含 .onnx + tokens.txt(或.onnx.json) + lexicon.txt")
        return
    }
    val mode = args[0].lowercase()
    val modelDir = File(args[1])
    val outDir = File(args.getOrNull(2) ?: "./mobei_demo_out").apply { mkdirs() }

    require(modelDir.isDirectory) { "模型目录不存在: ${modelDir.absolutePath}" }

    if (mode == "bench") {
        runStandardBenchmark(modelDir, outDir)
        return
    }

    println("正在加载漠北引擎模型: ${modelDir.absolutePath} ...")
    val tOpen0 = System.nanoTime()
    MobeiTtsEngine.open(modelDir).use { engine ->
        val openMs = (System.nanoTime() - tOpen0) / 1_000_000L
        println("加载完成 (${openMs}ms): arch=${engine.architecture}, sr=${engine.sampleRate}Hz, speakers=${engine.availableSpeakers.joinToString { "${it.sid}:${it.displayName}" }}")

        if (mode == "basic" || mode == "all") {
            runBasicWavExample(engine, File(outDir, "demo1_basic.wav"))
        }
        if (mode == "streaming" || mode == "all") {
            runStreamingExample(engine, File(outDir, "demo2_streaming.wav"))
        }
        if (mode == "dialogue" || mode == "all") {
            runDialogueNovelExample(engine, File(outDir, "demo3_dialogue.wav"))
        }
    }
}

/**
 * 栗子 1：基础文字转语音，写出 16-bit WAV 文件
 */
private fun runBasicWavExample(engine: MobeiTtsEngine, outFile: File) {
    println("\n=== [栗子 1] 基础文本规范化 + WAV 合成 ===")
    val text = "第128章 08:05，她微微一怔，冷冷地说道：“今天室外38.5℃，差一点就赶不上早班车了！”"
    println("原文: $text")
    println("规范化: ${MobeiTextNormalizer.normalizeForKokoro(text)}")

    val res = engine.synthesizePcm16(text, sid = engine.defaultFemaleSid(), speed = 1.0f)
    val wavBytes = MobeiTtsEngine.encodeWavBytes(res.samples, res.sampleRate)
    outFile.writeBytes(wavBytes)

    val rtf = if (res.durationSec > 0f) (res.inferenceMs / 1000f) / res.durationSec else 0f
    println("输出: ${outFile.absolutePath} (${wavBytes.size} bytes, ${"%.2f".format(res.durationSec)}s, infer=${res.inferenceMs}ms, RTF=${"%.3f".format(rtf)})")
}

/**
 * 栗子 2：流式分块合成，观察首包响应延迟与结巴/省略号自然呼吸停顿
 */
private fun runStreamingExample(engine: MobeiTtsEngine, outFile: File) = runBlocking {
    println("\n=== [栗子 2] 流式推送与呼吸停顿演示 ===")
    val text = "“才、才没有这种事呢！”他顿了一下……压低声音缓缓说道，窗外的风雪正悄无声息地飘落下来。"
    val pcmStream = ByteArrayOutputStream()
    val t0 = System.nanoTime()
    var firstPacketMs = -1L
    var chunkCount = 0
    var totalSamples = 0

    engine.synthesizePcm16Streaming(
        text = text,
        sid = engine.defaultFemaleSid(),
        speed = 1.0f,
    ) { samples, gapBefore ->
        chunkCount++
        if (firstPacketMs < 0L) {
            firstPacketMs = (System.nanoTime() - t0) / 1_000_000L
        }
        val gapMs = (gapBefore * 1000f / engine.sampleRate).toInt()
        val durMs = (samples.size * 1000f / engine.sampleRate).toInt()
        println("  chunk #$chunkCount: gapBefore=${gapMs}ms, audio=${durMs}ms (${samples.size} samples)")

        repeat(gapBefore) {
            pcmStream.write(0)
            pcmStream.write(0)
        }
        val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) buf.putShort(s)
        pcmStream.write(buf.array())
        totalSamples += gapBefore + samples.size
    }

    val pcmRaw = pcmStream.toByteArray()
    val shorts = ShortArray(pcmRaw.size / 2)
    ByteBuffer.wrap(pcmRaw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(shorts)
    val wavBytes = MobeiTtsEngine.encodeWavBytes(shorts, engine.sampleRate)
    outFile.writeBytes(wavBytes)

    val totalMs = (System.nanoTime() - t0) / 1_000_000L
    println("流式汇总: 首包延迟=${firstPacketMs}ms, 总耗时=${totalMs}ms, 块数=$chunkCount, 总时长=${"%.2f".format(totalSamples / engine.sampleRate.toFloat())}s -> ${outFile.name}")
}

/**
 * 栗子 3：小说长文自动区分旁白 / 男声 / 女声角色并按段落与语气停顿拼接
 */
private fun runDialogueNovelExample(engine: MobeiTtsEngine, outFile: File) {
    println("\n=== [栗子 3] 小说自动分角色 + 语气停顿拼接 ===")
    val chapterLines = listOf(
        "夜色渐深，走廊里突然传出一阵轻微的脚步声。",
        "少女警觉地握紧手中的长剑，冷冷地问道：“是谁在外面？”",
        "门外沉默了片刻，一个少年无奈地叹了口气：“是我……我得赶紧把密信交给你。”",
        "他跑得气喘吁吁，却还是露出了一丝微笑。",
    )
    val segments = MobeiRoleSplitter.splitByRules(chapterLines)
    val outPcm = ArrayList<Short>()
    val baseFemale = engine.defaultFemaleSid()

    for ((idx, seg) in segments.withIndex()) {
        val sid = engine.pickSpeakerForGender(baseFemale, seg.gender)
        val effSpeed = MobeiTtsEngine.expressiveSpeed(1.0f, seg)
        val nextSeg = segments.getOrNull(idx + 1)
        val pauseMs = MobeiTtsEngine.recommendedPauseMs(seg, nextSeg, 1.0f)

        val res = engine.synthesizePcm16(seg.text, sid = sid, speed = effSpeed)
        println("  [${seg.gender} sid=$sid ${"%.2f".format(effSpeed)}x pause=${pauseMs}ms] ${seg.text}")
        for (s in res.samples) outPcm.add(s)
        val silenceSamples = (res.sampleRate * pauseMs) / 1000
        repeat(silenceSamples) { outPcm.add(0) }
    }

    val wavBytes = MobeiTtsEngine.encodeWavBytes(outPcm.toShortArray(), engine.sampleRate)
    outFile.writeBytes(wavBytes)
    println("整章合成完毕: ${outFile.absolutePath} (${"%.2f".format(outPcm.size / engine.sampleRate.toFloat())}s)")
}

private fun jsonEscape(s: String): String = buildString(s.length + 8) {
    append('"')
    for (c in s) {
        when (c) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            else -> append(c)
        }
    }
    append('"')
}

/**
 * 标准 12 句中文小说评测集跑分：
 * 覆盖常规旁白、情绪对话、多音字消歧、三声变调、数字/时间/温度规范化、结巴与省略号停顿及长难句。
 */
private fun runStandardBenchmark(modelDir: File, outDir: File) = runBlocking {
    val corpus = listOf(
        "夜色渐深，走廊里突然传出一阵轻微的脚步声。",
        "少女警觉地握紧手中的长剑，冷冷地问道：“是谁在外面？”",
        "门外沉默了片刻，少年叹了口气：“是我……我得赶紧把密信交给你。”",
        "他跑得飞快，差一点就撞上了站在原地不动的黑衣人。",
        "第128章，清晨08:05，窗外气温骤降到3.5℃，北风卷着细雪呼啸而过。",
        "“才、才没有这种事呢！”她涨红了脸，下意识地往后退了半步。",
        "山川异域，风月同天，这世间的重逢大多早有伏笔。",
        "老板慢慢地放下茶杯，不紧不慢地说道：“这件事可没那么简单。”",
        "这一趟远行足足走了365天，成功率据说连15%都不到。",
        "你好，请问前面那条古街往左拐就能到达渡口吗？",
        "大雨倾盆而下，屋檐上的水珠连成细密的雨帘，敲打着青石板发出清脆的声响。",
        "他回过头，看着漫天星河轻声呢喃：“总有一天，我们会再次相见的。”",
    )

    // 删除已有二进制词典缓存与优化图缓存，以测量真实冷启动时间
    modelDir.listFiles()?.filter {
        it.name.startsWith(".mobei_") && (it.name.endsWith(".bin") || it.name.endsWith(".ortcache") || it.name.endsWith(".tmp"))
    }?.forEach { it.delete() }
    File(modelDir, ".mobei_cache").deleteRecursively()

    val tCold0 = System.nanoTime()
    MobeiTtsEngine.open(modelDir).close()
    val coldLoadMs = (System.nanoTime() - tCold0) / 1_000_000L

    val tWarm0 = System.nanoTime()
    MobeiTtsEngine.open(modelDir).use { engine ->
        val warmLoadMs = (System.nanoTime() - tWarm0) / 1_000_000L
        val sid = engine.defaultFemaleSid()
        val onnxSizeMb = (modelDir.listFiles()?.firstOrNull { it.name.endsWith(".onnx") }?.length() ?: 0L) / (1024.0 * 1024.0)

        // 预热 1 句（不计入评测）
        engine.synthesizePcm16("预热测试句子。", sid = sid, speed = 1.0f)

        val entriesJson = ArrayList<String>()
        var totalInferMs = 0L
        var totalAudioSec = 0.0
        var totalChars = 0
        val ttfas = ArrayList<Long>()

        for ((idx, text) in corpus.withIndex()) {
            val wavName = "sent_%02d.wav".format(idx + 1)
            val wavFile = File(outDir, wavName)
            val pcmOut = ArrayList<Short>()
            val t0 = System.nanoTime()
            var ttfaMs = -1L
            engine.synthesizePcm16Streaming(text = text, sid = sid, speed = 1.0f) { chunk, gapBefore ->
                if (ttfaMs < 0L) {
                    ttfaMs = (System.nanoTime() - t0) / 1_000_000L
                }
                repeat(gapBefore) { pcmOut.add(0) }
                for (s in chunk) pcmOut.add(s)
            }
            val inferMs = (System.nanoTime() - t0) / 1_000_000L
            val audioSec = pcmOut.size.toDouble() / engine.sampleRate
            val rtf = if (audioSec > 0.0) (inferMs / 1000.0) / audioSec else 0.0
            if (ttfaMs < 0L) ttfaMs = inferMs

            val wavBytes = MobeiTtsEngine.encodeWavBytes(pcmOut.toShortArray(), engine.sampleRate)
            wavFile.writeBytes(wavBytes)

            totalInferMs += inferMs
            totalAudioSec += audioSec
            totalChars += text.length
            ttfas.add(ttfaMs)

            entriesJson.add(
                """    {"id": ${idx + 1}, "wav": ${jsonEscape(wavName)}, "text": ${jsonEscape(text)}, "chars": ${text.length}, "infer_ms": $inferMs, "ttfa_ms": $ttfaMs, "audio_sec": ${"%.3f".format(audioSec)}, "rtf": ${"%.4f".format(rtf)}}"""
            )
            println("  [%02d/12] ttfa=%4dms | infer=%4dms | audio=%5.2fs | RTF=%.3f | %s".format(idx + 1, ttfaMs, inferMs, audioSec, rtf, text.take(24)))
        }

        val overallRtf = if (totalAudioSec > 0.0) (totalInferMs / 1000.0) / totalAudioSec else 0.0
        val avgTtfaMs = if (ttfas.isNotEmpty()) ttfas.average() else 0.0
        val charsPerSec = if (totalInferMs > 0L) totalChars / (totalInferMs / 1000.0) else 0.0

        val manifest = """
{
  "model_dir": ${jsonEscape(modelDir.name)},
  "architecture": ${jsonEscape(engine.architecture.toString())},
  "sample_rate": ${engine.sampleRate},
  "onnx_size_mb": ${"%.2f".format(onnxSizeMb)},
  "cold_load_ms": $coldLoadMs,
  "warm_load_ms": $warmLoadMs,
  "total_sentences": ${corpus.size},
  "total_chars": $totalChars,
  "total_infer_ms": $totalInferMs,
  "total_audio_sec": ${"%.3f".format(totalAudioSec)},
  "overall_rtf": ${"%.4f".format(overallRtf)},
  "speedup_x": ${"%.2f".format(if (overallRtf > 0) 1.0 / overallRtf else 0.0)},
  "avg_ttfa_ms": ${"%.1f".format(avgTtfaMs)},
  "chars_per_sec": ${"%.1f".format(charsPerSec)},
  "items": [
${entriesJson.joinToString(",\n")}
  ]
}
        """.trimIndent()
        File(outDir, "benchmark_report.json").writeText(manifest)
        println(
            "\n==> BENCHMARK SUMMARY [${modelDir.name}]: arch=${engine.architecture}, size=${"%.1f".format(onnxSizeMb)}MB, " +
                "cold=${coldLoadMs}ms, warm=${warmLoadMs}ms, avgTTFA=${"%.0f".format(avgTtfaMs)}ms, " +
                "RTF=${"%.3f".format(overallRtf)} (${"%.1f".format(if (overallRtf > 0) 1.0 / overallRtf else 0.0)}x real-time), " +
                "throughput=${"%.1f".format(charsPerSec)} chars/s"
        )
    }
}

