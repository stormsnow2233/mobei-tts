package com.storm.mobei.demo.android

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.storm.mobei.tts.android.MobeiAudioTrackPlayer
import com.storm.mobei.tts.android.MobeiModelDownloader
import com.storm.mobei.tts.android.MobeiVoicePack
import com.storm.mobei.tts.core.MobeiTtsEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * 栗子 4：Android Jetpack Compose 最小完整集成示例
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    MobeiDemoScreen()
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun MobeiDemoScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val modelDir = remember { File(context.filesDir, "mobei_models/active") }

    var engine by remember { mutableStateOf<MobeiTtsEngine?>(null) }
    var player by remember { mutableStateOf<MobeiAudioTrackPlayer?>(null) }
    var selectedSid by remember { mutableIntStateOf(0) }
    var speed by remember { mutableFloatStateOf(1.0f) }
    var statusText by remember { mutableStateOf("请先点击下方下载一个离线语音包") }
    var downloadProgress by remember { mutableFloatStateOf(-1f) }
    var inputText by remember {
        mutableStateOf(
            "夜色渐深，走廊里突然传出一阵轻微的脚步声。\n" +
                "少女警觉地握紧长剑，冷冷地问道：“是谁在外面？”\n" +
                "少年叹了口气：“是我……我得赶紧把密信交给你，差一点就晚了！”"
        )
    }

    fun reloadEngine() {
        scope.launch {
            player?.stop()
            engine?.close()
            player = null
            engine = null
            if (!MobeiModelDownloader.isModelReady(modelDir)) {
                statusText = "本地尚无语音模型，请选择语音包下载"
                return@launch
            }
            statusText = "正在加载 ONNX 语音模型..."
            val loaded = withContext(Dispatchers.IO) {
                MobeiModelDownloader.openEngineIfReady(modelDir)
            }
            if (loaded != null) {
                engine = loaded
                selectedSid = loaded.defaultFemaleSid()
                player = MobeiAudioTrackPlayer(loaded, scope)
                statusText = "模型已就绪 (${loaded.architecture}, ${loaded.sampleRate}Hz)"
            } else {
                statusText = "模型加载失败"
            }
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

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("漠北离线 TTS 示例 (Android Compose)", style = MaterialTheme.typography.titleLarge)
        Text(statusText, style = MaterialTheme.typography.bodyMedium)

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
                    enabled = downloadProgress < 0f,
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
                    Text(pack.displayName.substringBefore('（') + " (${pack.approxSizeMb}MB)")
                }
            }
        }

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
                .height(160.dp),
        )

        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(
                enabled = player != null && playbackState?.isPlaying != true,
                onClick = { player?.speakArticle(inputText, selectedSid, speed) },
                modifier = Modifier.weight(1f),
            ) {
                Text("开始朗读")
            }
            OutlinedButton(
                enabled = playbackState?.isPlaying == true,
                onClick = { player?.stop() },
                modifier = Modifier.weight(1f),
            ) {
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
}
