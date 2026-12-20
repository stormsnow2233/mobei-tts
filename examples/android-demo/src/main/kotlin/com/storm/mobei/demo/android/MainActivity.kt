package com.storm.mobei.demo.android

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.storm.mobei.tts.android.MobeiAudioTrackPlayer
import com.storm.mobei.tts.android.MobeiModelDownloader
import com.storm.mobei.tts.android.MobeiVoicePack
import com.storm.mobei.tts.core.MobeiTtsEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

/**
 * 漠北离线语音引擎 · 手机端性能跑分与试听实验室 (Mobei Bench)
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val dark = isSystemInDarkTheme()
            val scheme = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                if (dark) dynamicDarkColorScheme(this) else dynamicLightColorScheme(this)
            } else {
                if (dark) darkColorScheme() else lightColorScheme()
            }
            MaterialTheme(colorScheme = scheme) {
                Surface(modifier = Modifier.fillMaxSize()) {
                    MobeiBenchApp()
                }
            }
        }
    }
}

private val BENCHMARK_CORPUS = listOf(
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

private data class SentenceBenchItem(
    val index: Int,
    val text: String,
    val ttfaMs: Long,
    val inferMs: Long,
    val audioSec: Double,
    val rtf: Double,
)

private data class DeviceBenchResult(
    val deviceName: String,
    val socName: String,
    val cpuCores: Int,
    val threadsUsed: Int,
    val modelName: String,
    val architecture: String,
    val sampleRate: Int,
    val coldLoadMs: Long?,
    val warmLoadMs: Long,
    val avgTtfaMs: Double,
    val overallRtf: Double,
    val speedupX: Double,
    val charsPerSec: Double,
    val totalAudioSec: Double,
    val totalInferMs: Long,
    val score: Int,
    val tier: String,
    val items: List<SentenceBenchItem>,
) {
    fun toShareableReport(): String = buildString {
        appendLine("【漠北离线语音引擎 · 手机实测跑分】")
        appendLine("综合得分：$score 分（$tier）")
        appendLine("设备：$deviceName · $socName（${cpuCores}核，${threadsUsed}线程）")
        appendLine("模型：$modelName（$architecture / ${sampleRate}Hz）")
        if (coldLoadMs != null) {
            appendLine("加载耗时：冷启动 ${coldLoadMs}ms / 热启动 ${warmLoadMs}ms")
        } else {
            appendLine("加载耗时：热启动 ${warmLoadMs}ms")
        }
        appendLine("平均首包 (TTFA)：${avgTtfaMs.roundToInt()} ms")
        appendLine("实时率 (RTF)：${"%.3f".format(overallRtf)}（${"%.1f".format(speedupX)}x 实时速度）")
        appendLine("吞吐率：${"%.1f".format(charsPerSec)} 字/秒（共合成 ${"%.1f".format(totalAudioSec)}s 语音，耗时 ${totalInferMs}ms）")
    }
}

private fun detectDeviceInfo(): Triple<String, String, Int> {
    val brand = Build.MANUFACTURER.orEmpty().trim()
    val model = Build.MODEL.orEmpty().trim()
    val deviceName = if (model.startsWith(brand, ignoreCase = true)) model else "$brand $model".trim()
    val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        Build.SOC_MODEL.takeIf { !it.isNullOrBlank() && it != Build.UNKNOWN } ?: Build.HARDWARE
    } else {
        Build.HARDWARE
    }
    val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
    return Triple(deviceName.ifBlank { "Android Device" }, soc.orEmpty().ifBlank { "ARM64" }, cores)
}

private fun computeBenchScore(speedupX: Double, avgTtfaMs: Double, warmLoadMs: Long): Pair<Int, String> {
    val speedPart = speedupX * 260.0
    val ttfaPart = (1000.0 / avgTtfaMs.coerceAtLeast(25.0)) * 180.0
    val loadPart = (1000.0 / warmLoadMs.coerceAtLeast(120L).toDouble()) * 220.0
    val score = (speedPart + ttfaPart + loadPart).roundToInt().coerceAtLeast(100)
    val tier = when {
        score >= 9000 -> "S+ 旗舰瞬时"
        score >= 6000 -> "S 极速流畅"
        score >= 3500 -> "A 畅快离线"
        score >= 1800 -> "B 标准可用"
        else -> "C 轻度吃力"
    }
    return score to tier
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3Api::class)
@Composable
fun MobeiBenchApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val modelDir = remember { File(context.filesDir, "mobei_models/active") }
    val (deviceName, socName, cpuCores) = remember { detectDeviceInfo() }

    var selectedTab by remember { mutableIntStateOf(0) }
    var engine by remember { mutableStateOf<MobeiTtsEngine?>(null) }
    var player by remember { mutableStateOf<MobeiAudioTrackPlayer?>(null) }
    var selectedSid by remember { mutableIntStateOf(0) }
    var speed by remember { mutableFloatStateOf(1.0f) }
    var statusText by remember { mutableStateOf("请先选择下方离线语音包下载") }
    var downloadProgress by remember { mutableFloatStateOf(-1f) }
    var activeModelName by remember { mutableStateOf("未安装") }

    // 跑分状态
    var includeColdTest by remember { mutableStateOf(true) }
    var isBenchmarking by remember { mutableStateOf(false) }
    var benchProgress by remember { mutableFloatStateOf(0f) }
    var benchStepLabel by remember { mutableStateOf("") }
    var benchResult by remember { mutableStateOf<DeviceBenchResult?>(null) }
    var showDetails by remember { mutableStateOf(false) }

    var inputText by remember {
        mutableStateOf(
            "夜色渐深，走廊里突然传出一阵轻微的脚步声。\n" +
                "少女警觉地握紧长剑，冷冷地问道：“是谁在外面？”\n" +
                "少年叹了口气：“是我……我得赶紧把密信交给你，差一点就晚了！”"
        )
    }

    fun detectActiveModelName(): String {
        val onnx = modelDir.listFiles { f ->
            f.isFile && f.name.endsWith(".onnx", ignoreCase = true) && !f.name.startsWith(".mobei_")
        }?.firstOrNull()?.name ?: return "未安装"
        return when {
            onnx.contains("suxin", true) -> "苏心轻语 INT8"
            onnx.contains("xiao_ya", true) -> "小雅女声"
            onnx.contains("chaowen", true) -> "超文男声"
            onnx.contains("kokoro", true) -> "Kokoro-82M"
            else -> onnx.removeSuffix(".onnx")
        }
    }

    fun reloadEngine() {
        scope.launch {
            player?.stop()
            engine?.close()
            player = null
            engine = null
            activeModelName = detectActiveModelName()
            if (!MobeiModelDownloader.isModelReady(modelDir)) {
                statusText = "本地尚无语音模型，请选择下方语音包下载"
                return@launch
            }
            statusText = "正在加载 ONNX 语音模型..."
            val t0 = System.nanoTime()
            val loaded = withContext(Dispatchers.IO) {
                MobeiModelDownloader.openEngineIfReady(modelDir)
            }
            val ms = (System.nanoTime() - t0) / 1_000_000L
            if (loaded != null) {
                engine = loaded
                selectedSid = loaded.defaultFemaleSid()
                player = MobeiAudioTrackPlayer(loaded, scope)
                statusText = "已就绪 · $activeModelName（加载 ${ms}ms · ${loaded.sampleRate}Hz）"
            } else {
                statusText = "模型加载失败"
            }
        }
    }

    fun runMobileBenchmark() {
        if (isBenchmarking || downloadProgress >= 0f) return
        if (!MobeiModelDownloader.isModelReady(modelDir)) {
            Toast.makeText(context, "请先下载一个语音包再跑分", Toast.LENGTH_SHORT).show()
            return
        }
        scope.launch {
            isBenchmarking = true
            benchResult = null
            benchProgress = 0f
            benchStepLabel = "准备环境…"
            player?.stop()
            engine?.close()
            player = null
            engine = null

            val result = withContext(Dispatchers.Default) {
                val threads = MobeiTtsEngine.recommendedThreads()
                var coldMs: Long? = null
                if (includeColdTest) {
                    withContext(Dispatchers.Main) {
                        benchStepLabel = "1/3 正在测冷启动（重建词典缓存 + ONNX 优化图）…"
                        benchProgress = 0.06f
                    }
                    modelDir.listFiles()?.filter {
                        it.name.startsWith(".mobei_") && (it.name.endsWith(".bin") || it.name.endsWith(".tmp"))
                    }?.forEach { it.delete() }
                    File(modelDir, ".mobei_cache").deleteRecursively()

                    val tCold0 = System.nanoTime()
                    MobeiTtsEngine.open(modelDir, threads).close()
                    coldMs = (System.nanoTime() - tCold0) / 1_000_000L
                }

                withContext(Dispatchers.Main) {
                    benchStepLabel = "2/3 正在测热启动（命中 .mobei_cache 优化图缓存）…"
                    benchProgress = 0.14f
                }
                val tWarm0 = System.nanoTime()
                val benchEngine = MobeiTtsEngine.open(modelDir, threads)
                val warmMs = (System.nanoTime() - tWarm0) / 1_000_000L

                val sid = benchEngine.defaultFemaleSid()
                // 预热 1 句，不计入正式成绩
                benchEngine.synthesizePcm16("预热测试句子。", sid = sid, speed = 1.0f)

                val items = ArrayList<SentenceBenchItem>(BENCHMARK_CORPUS.size)
                var totalInferMs = 0L
                var totalAudioSec = 0.0
                var totalChars = 0
                val ttfas = ArrayList<Long>(BENCHMARK_CORPUS.size)

                for ((idx, sentence) in BENCHMARK_CORPUS.withIndex()) {
                    withContext(Dispatchers.Main) {
                        benchStepLabel = "3/3 正在合成第 ${idx + 1} / ${BENCHMARK_CORPUS.size} 句…"
                        benchProgress = 0.18f + 0.80f * (idx.toFloat() / BENCHMARK_CORPUS.size)
                    }
                    var totalSamples = 0
                    var ttfaMs = -1L
                    val t0 = System.nanoTime()
                    benchEngine.synthesizePcm16Streaming(sentence, sid = sid, speed = 1.0f) { chunk, gapBefore ->
                        if (ttfaMs < 0L) {
                            ttfaMs = (System.nanoTime() - t0) / 1_000_000L
                        }
                        totalSamples += gapBefore + chunk.size
                    }
                    val inferMs = (System.nanoTime() - t0) / 1_000_000L
                    if (ttfaMs < 0L) ttfaMs = inferMs
                    val audioSec = totalSamples.toDouble() / benchEngine.sampleRate
                    val rtf = if (audioSec > 0.0) (inferMs / 1000.0) / audioSec else 0.0

                    totalInferMs += inferMs
                    totalAudioSec += audioSec
                    totalChars += sentence.length
                    ttfas.add(ttfaMs)
                    items.add(SentenceBenchItem(idx + 1, sentence, ttfaMs, inferMs, audioSec, rtf))
                }

                val overallRtf = if (totalAudioSec > 0.0) (totalInferMs / 1000.0) / totalAudioSec else 0.0
                val speedupX = if (overallRtf > 0.0) 1.0 / overallRtf else 0.0
                val avgTtfa = if (ttfas.isNotEmpty()) ttfas.average() else 0.0
                val charsPerSec = if (totalInferMs > 0L) totalChars / (totalInferMs / 1000.0) else 0.0
                val (score, tier) = computeBenchScore(speedupX, avgTtfa, warmMs)

                val res = DeviceBenchResult(
                    deviceName = deviceName,
                    socName = socName,
                    cpuCores = cpuCores,
                    threadsUsed = threads,
                    modelName = detectActiveModelName(),
                    architecture = benchEngine.architecture.toString(),
                    sampleRate = benchEngine.sampleRate,
                    coldLoadMs = coldMs,
                    warmLoadMs = warmMs,
                    avgTtfaMs = avgTtfa,
                    overallRtf = overallRtf,
                    speedupX = speedupX,
                    charsPerSec = charsPerSec,
                    totalAudioSec = totalAudioSec,
                    totalInferMs = totalInferMs,
                    score = score,
                    tier = tier,
                    items = items,
                )
                res to benchEngine
            }

            benchResult = result.first
            engine = result.second
            selectedSid = result.second.defaultFemaleSid()
            player = MobeiAudioTrackPlayer(result.second, scope)
            activeModelName = result.first.modelName
            statusText = "跑分完成 · ${result.first.score} 分（${result.first.tier}）"
            benchProgress = 1f
            benchStepLabel = "跑分完成"
            isBenchmarking = false
        }
    }

    DisposableEffect(Unit) {
        reloadEngine()
        onDispose {
            player?.stop()
            engine?.close()
        }
    }

    val playbackState = player?.state?.collectAsState()?.value

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("漠北跑分 · Mobei Bench", fontWeight = FontWeight.Bold, fontSize = 18.sp)
                        Text(
                            "$deviceName · $socName (${cpuCores}核)",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                },
            )
        },
    ) { innerPad ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPad)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                SegmentedButton(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    shape = SegmentedButtonDefaults.itemShape(0, 2),
                    icon = { Icon(Icons.Rounded.Speed, null, Modifier.size(18.dp)) },
                ) { Text("手机性能跑分") }
                SegmentedButton(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    shape = SegmentedButtonDefaults.itemShape(1, 2),
                    icon = { Icon(Icons.Rounded.PlayArrow, null, Modifier.size(18.dp)) },
                ) { Text("文本试听") }
            }

            // 语音包管理卡片
            OutlinedCard(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(16.dp),
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("离线语音包", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                        Text(
                            activeModelName,
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                    Text(
                        statusText,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (downloadProgress in 0f..1f) {
                        LinearProgressIndicator(
                            progress = { downloadProgress },
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        listOf(
                            MobeiVoicePack.SUXIN_LIGHT,
                            MobeiVoicePack.XIAOYA,
                            MobeiVoicePack.CHAOWEN_ADDON,
                            MobeiVoicePack.KOKORO_V11,
                        ).forEach { pack ->
                            OutlinedButton(
                                enabled = downloadProgress < 0f && !isBenchmarking,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                onClick = {
                                    scope.launch {
                                        downloadProgress = 0f
                                        val res = MobeiModelDownloader.installPack(pack, modelDir) { prog ->
                                            downloadProgress = prog.fraction
                                            statusText = prog.message
                                        }
                                        downloadProgress = -1f
                                        if (res.isSuccess) {
                                            reloadEngine()
                                        } else {
                                            statusText = "下载失败: ${res.exceptionOrNull()?.message}"
                                        }
                                    }
                                },
                            ) {
                                Text(
                                    pack.displayName.substringBefore('（') + " (${pack.approxSizeMb}MB)",
                                    fontSize = 12.sp,
                                )
                            }
                        }
                    }
                }
            }

            if (selectedTab == 0) {
                // 跑分控制区
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text("包含冷启动缓存重建测试", style = MaterialTheme.typography.bodyMedium)
                                Text(
                                    "清空优化图缓存以同时测出冷启动与热启动对比",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Switch(
                                checked = includeColdTest,
                                onCheckedChange = { includeColdTest = it },
                                enabled = !isBenchmarking,
                            )
                        }

                        Button(
                            onClick = { runMobileBenchmark() },
                            enabled = !isBenchmarking && downloadProgress < 0f && engine != null,
                            modifier = Modifier.fillMaxWidth().height(48.dp),
                            shape = RoundedCornerShape(14.dp),
                        ) {
                            Icon(Icons.Rounded.Speed, null, Modifier.size(20.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(if (isBenchmarking) "正在全速跑分…" else "开始 12 句标准小说跑分", fontWeight = FontWeight.SemiBold)
                        }

                        if (isBenchmarking) {
                            LinearProgressIndicator(
                                progress = { benchProgress },
                                modifier = Modifier.fillMaxWidth(),
                            )
                            Text(
                                benchStepLabel,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                    }
                }

                // 跑分战报卡片
                val res = benchResult
                if (res != null) {
                    ElevatedCard(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(20.dp),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column {
                                    Text(
                                        "综合性能得分",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Row(verticalAlignment = Alignment.Bottom) {
                                        Text(
                                            "${res.score}",
                                            fontSize = 38.sp,
                                            fontWeight = FontWeight.ExtraBold,
                                            color = MaterialTheme.colorScheme.primary,
                                        )
                                        Spacer(Modifier.width(6.dp))
                                        Text(
                                            "分",
                                            fontSize = 15.sp,
                                            modifier = Modifier.padding(bottom = 6.dp),
                                        )
                                    }
                                }
                                Surface(
                                    shape = RoundedCornerShape(12.dp),
                                    color = MaterialTheme.colorScheme.primaryContainer,
                                ) {
                                    Text(
                                        res.tier,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                        style = MaterialTheme.typography.labelLarge,
                                        fontWeight = FontWeight.Bold,
                                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    )
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                MetricTile(
                                    label = "实时倍率 (RTF)",
                                    value = "${"%.1f".format(res.speedupX)}x",
                                    sub = "RTF ${"%.3f".format(res.overallRtf)}",
                                    modifier = Modifier.weight(1f),
                                )
                                MetricTile(
                                    label = "平均首包 TTFA",
                                    value = "${res.avgTtfaMs.roundToInt()} ms",
                                    sub = "越低越跟手",
                                    modifier = Modifier.weight(1f),
                                )
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                MetricTile(
                                    label = "热加载 / 冷加载",
                                    value = "${res.warmLoadMs} ms",
                                    sub = if (res.coldLoadMs != null) "冷启动 ${res.coldLoadMs} ms" else "未测冷启动",
                                    modifier = Modifier.weight(1f),
                                )
                                MetricTile(
                                    label = "吞吐率",
                                    value = "${"%.1f".format(res.charsPerSec)}",
                                    sub = "字 / 秒",
                                    modifier = Modifier.weight(1f),
                                )
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                OutlinedButton(
                                    onClick = { showDetails = !showDetails },
                                    modifier = Modifier.weight(1f),
                                ) {
                                    Text(if (showDetails) "收起 12 句明细" else "查看 12 句明细")
                                }
                                Button(
                                    onClick = {
                                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                                        cm?.setPrimaryClip(ClipData.newPlainText("mobei_bench", res.toShareableReport()))
                                        Toast.makeText(context, "跑分战报已复制到剪贴板", Toast.LENGTH_SHORT).show()
                                    },
                                    modifier = Modifier.weight(1f),
                                ) {
                                    Icon(Icons.Rounded.ContentCopy, null, Modifier.size(16.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("复制战报")
                                }
                            }

                            if (showDetails) {
                                HorizontalDivider()
                                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                    res.items.forEach { it ->
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                        ) {
                                            Text(
                                                "#${"%02d".format(it.index)} ${it.text.take(12)}…",
                                                style = MaterialTheme.typography.bodySmall,
                                                modifier = Modifier.weight(1f),
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                            )
                                            Text(
                                                "TTFA ${it.ttfaMs}ms · RTF ${"%.3f".format(it.rtf)}",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 底部设备说明
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(0.5.dp, MaterialTheme.colorScheme.outlineVariant),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(Icons.Rounded.Memory, null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.primary)
                        Text(
                            "跑分使用与仓库 README 完全一致的 12 句中文小说标准语料（纯 CPU 离线推理，推荐 ${MobeiTtsEngine.recommendedThreads()} 线程）。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            } else {
                // Tab 2: 试听朗读
                val speakers = engine?.availableSpeakers.orEmpty()
                if (speakers.isNotEmpty()) {
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        speakers.forEach { sp ->
                            FilterChip(
                                selected = selectedSid == sp.sid,
                                onClick = { selectedSid = sp.sid },
                                label = { Text(sp.displayName) },
                            )
                        }
                    }
                }

                Column {
                    Text("语速倍率: ${"%.2f".format(speed)}x", style = MaterialTheme.typography.labelLarge)
                    Slider(
                        value = speed,
                        onValueChange = { speed = it },
                        valueRange = 0.7f..1.6f,
                    )
                }

                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    label = { Text("输入中文/中英混合小说或文本") },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(150.dp),
                )

                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Button(
                        enabled = player != null && playbackState?.isPlaying != true && !isBenchmarking,
                        onClick = { player?.speakArticle(inputText, selectedSid, speed) },
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Rounded.PlayArrow, null, Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("开始朗读")
                    }
                    OutlinedButton(
                        enabled = playbackState?.isPlaying == true,
                        onClick = { player?.stop() },
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Rounded.Stop, null, Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("停止")
                    }
                }

                if (playbackState?.isPlaying == true) {
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(12.dp)) {
                            Text(
                                "正在朗读 ${playbackState.currentSegmentIndex + 1} / ${playbackState.totalSegments}" +
                                    if (playbackState.isBuffering) "（合成中…）" else "",
                                style = MaterialTheme.typography.labelMedium,
                            )
                            Spacer(Modifier.height(4.dp))
                            Text(playbackState.currentSegmentText, style = MaterialTheme.typography.bodyMedium)
                        }
                    }
                }
            }

            Spacer(Modifier.height(16.dp))
        }
    }
}

@Composable
private fun MetricTile(
    label: String,
    value: String,
    sub: String,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                value,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                sub,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}
