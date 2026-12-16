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
 *   - all       : 依次运行以上全部 3 个示例
 */
fun main(args: Array<String>) {
    if (args.size < 2) {
        println("用法: mobei-demo <basic|streaming|dialogue|all> <模型目录> [输出目录=./mobei_demo_out]")
        println("模型目录需包含 .onnx + tokens.txt(或.onnx.json) + lexicon.txt")
        return
    }
    val mode = args[0].lowercase()
    val modelDir = File(args[1])
    val outDir = File(args.getOrNull(2) ?: "./mobei_demo_out").apply { mkdirs() }

    require(modelDir.isDirectory) { "模型目录不存在: ${modelDir.absolutePath}" }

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
