package com.storm.mobei.tts.android

import com.storm.mobei.tts.core.MobeiLexicon
import com.storm.mobei.tts.core.MobeiTtsEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

enum class MobeiVoicePack(
    val id: String,
    val displayName: String,
    val subtitle: String,
    val approxSizeMb: Int,
) {
    SUXIN_LIGHT(
        id = "suxin-light",
        displayName = "苏心轻语（中英双语 INT8）",
        subtitle = "CosyVoice3 蒸馏轻量声线，支持中文和英文自然混读",
        approxSizeMb = 68,
    ),
    XIAOYA(
        id = "xiao_ya",
        displayName = "小雅女声（高速清亮 FP32）",
        subtitle = "高清晰中文小说女声，端侧 RTF ~0.15",
        approxSizeMb = 58,
    ),
    CHAOWEN_ADDON(
        id = "chaowen-addon",
        displayName = "超文男声（男女对白增补包）",
        subtitle = "叠加到任意 Piper 主包即可自动双声线男女分角色朗读",
        approxSizeMb = 57,
    ),
    KOKORO_V11(
        id = "kokoro-v1.1",
        displayName = "Kokoro-82M 多音色（中文/英文）",
        subtitle = "多说话人音色库，支持精选清荷/朗润声线",
        approxSizeMb = 160,
    ),
}

data class DownloadProgress(
    val fraction: Float,
    val message: String,
)

/**
 * 漠北离线语音包下载与模型安装管理器（支持直连 + 多路镜像回退 + tar.bz2 解压校验）。
 */
object MobeiModelDownloader {

    private const val URL_SUXIN_ONNX =
        "https://huggingface.co/TEQUILA123/suxin-light/resolve/main/zh_en-suxin-light.int8-excldec.onnx"
    private const val URL_SUXIN_JSON =
        "https://huggingface.co/TEQUILA123/suxin-light/resolve/main/zh_en-suxin-light.int8-excldec.onnx.json"
    private const val URL_PIPER_LEXICON =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-zh-g2pw.txt"
    private const val URL_XIAOYA_TAR =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium.tar.bz2"
    private const val URL_CHAOWEN_TAR =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-chaowen-medium.tar.bz2"
    private const val URL_KOKORO_TAR =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2"

    private val client by lazy {
        OkHttpClient.Builder()
            .connectTimeout(25, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .build()
    }

    fun isModelReady(modelDir: File): Boolean {
        if (!modelDir.isDirectory) return false
        val hasOnnx = (modelDir.listFiles { _, name -> name.endsWith(".onnx", ignoreCase = true) } ?: emptyArray()).isNotEmpty()
        val hasLex = File(modelDir, "lexicon.txt").exists() || File(modelDir, "lexicon-zh.txt").exists()
        val hasTok = File(modelDir, "tokens.txt").exists() ||
            (modelDir.listFiles { _, name -> name.endsWith(".onnx.json", ignoreCase = true) } ?: emptyArray()).isNotEmpty()
        return hasOnnx && hasLex && hasTok
    }

    suspend fun installPack(
        pack: MobeiVoicePack,
        targetDir: File,
        onProgress: (DownloadProgress) -> Unit = {},
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            targetDir.mkdirs()
            val stagingDir = File(targetDir.parentFile ?: targetDir, "${targetDir.name}_staging_${System.currentTimeMillis()}")
            stagingDir.mkdirs()
            try {
                when (pack) {
                    MobeiVoicePack.SUXIN_LIGHT -> {
                        val onnxFile = File(stagingDir, "zh_en-suxin-light.int8-excldec.onnx")
                        val jsonFile = File(stagingDir, "zh_en-suxin-light.int8-excldec.onnx.json")
                        val lexFile = File(stagingDir, "lexicon.txt")
                        onProgress(DownloadProgress(0.02f, "正在下载苏心配置与音素表..."))
                        downloadWithMirrors(URL_SUXIN_JSON, jsonFile) { }
                        MobeiLexicon.parseTokensFromPiperJson(jsonFile)?.let {
                            File(stagingDir, "tokens.txt").writeText(it, Charsets.UTF_8)
                        }
                        onProgress(DownloadProgress(0.10f, "正在下载中文词典..."))
                        downloadWithMirrors(URL_PIPER_LEXICON, lexFile) { frac ->
                            onProgress(DownloadProgress(0.10f + frac * 0.15f, "正在下载词典 ${(frac * 100).toInt()}%"))
                        }
                        onProgress(DownloadProgress(0.25f, "正在下载苏心 ONNX 权重..."))
                        downloadWithMirrors(URL_SUXIN_ONNX, onnxFile) { frac ->
                            onProgress(DownloadProgress(0.25f + frac * 0.72f, "正在下载主模型 ${(frac * 100).toInt()}%"))
                        }
                        // 保留已有的超文男声增补权重（如用户先前装过）
                        copyExistingMaleAddonIfPresent(targetDir, stagingDir)
                        replaceDirectorySafely(stagingDir, targetDir)
                    }
                    MobeiVoicePack.XIAOYA -> {
                        installTarBz2Pack(URL_XIAOYA_TAR, stagingDir, onProgress)
                        copyExistingMaleAddonIfPresent(targetDir, stagingDir)
                        replaceDirectorySafely(stagingDir, targetDir)
                    }
                    MobeiVoicePack.CHAOWEN_ADDON -> {
                        installTarBz2Pack(URL_CHAOWEN_TAR, stagingDir, onProgress)
                        val maleOnnx = stagingDir.listFiles { _, name ->
                            name.endsWith(".onnx", true) && (name.contains("chaowen", true) || name.contains("male", true))
                        }?.firstOrNull() ?: stagingDir.listFiles { _, name -> name.endsWith(".onnx", true) }?.firstOrNull()
                            ?: error("超文男声模型包缺失 .onnx 文件")
                        maleOnnx.copyTo(File(targetDir, "zh_CN-chaowen-male.onnx"), overwrite = true)
                    }
                    MobeiVoicePack.KOKORO_V11 -> {
                        installTarBz2Pack(URL_KOKORO_TAR, stagingDir, onProgress)
                        replaceDirectorySafely(stagingDir, targetDir)
                    }
                }
                onProgress(DownloadProgress(1.0f, "语音包安装完成"))
                targetDir
            } finally {
                stagingDir.deleteRecursively()
            }
        }
    }

    private suspend fun installTarBz2Pack(
        url: String,
        destDir: File,
        onProgress: (DownloadProgress) -> Unit,
    ) {
        val archive = File(destDir, "_pack.tar.bz2")
        downloadWithMirrors(url, archive) { frac ->
            onProgress(DownloadProgress(frac * 0.85f, "正在下载模型包 ${(frac * 100).toInt()}%"))
        }
        onProgress(DownloadProgress(0.88f, "正在解压语音文件..."))
        TarArchiveInputStream(BZip2CompressorInputStream(BufferedInputStream(FileInputStream(archive)))).use { tis ->
            while (true) {
                currentCoroutineContext().ensureActive()
                val entry = tis.nextEntry ?: break
                if (entry.isDirectory) continue
                val fileName = File(entry.name).name
                val keep = fileName.endsWith(".onnx", true) ||
                    fileName.endsWith(".onnx.json", true) ||
                    fileName in setOf("tokens.txt", "lexicon.txt", "lexicon-zh.txt", "lexicon-us-en.txt", "voices.bin")
                if (!keep) continue
                val outFile = File(destDir, fileName)
                FileOutputStream(outFile).use { fos -> tis.copyTo(fos) }
            }
        }
        archive.delete()
    }

    private fun copyExistingMaleAddonIfPresent(currentDir: File, stagingDir: File) {
        if (!currentDir.isDirectory) return
        val maleFile = currentDir.listFiles { _, name ->
            name.endsWith(".onnx", true) && (name.contains("chaowen", true) || name.contains("male", true))
        }?.firstOrNull() ?: return
        maleFile.copyTo(File(stagingDir, maleFile.name), overwrite = true)
    }

    private fun replaceDirectorySafely(stagingDir: File, targetDir: File) {
        val oldFiles = targetDir.listFiles() ?: emptyArray()
        for (f in oldFiles) {
            if (!f.name.startsWith("zh_CN-chaowen")) f.deleteRecursively()
        }
        val newFiles = stagingDir.listFiles() ?: emptyArray()
        for (f in newFiles) {
            if (f.isFile) {
                f.copyTo(File(targetDir, f.name), overwrite = true)
            }
        }
    }

    private suspend fun downloadWithMirrors(
        rawUrl: String,
        dest: File,
        onProgress: (Float) -> Unit,
    ) {
        val candidates = buildMirrorUrls(rawUrl)
        var lastError: Throwable? = null
        for (url in candidates) {
            try {
                currentCoroutineContext().ensureActive()
                val req = Request.Builder()
                    .url(url)
                    .header("User-Agent", "MobeiTTS-Android/1.0")
                    .build()
                client.newCall(req).execute().use { resp ->
                    if (!resp.isSuccessful) error("HTTP ${resp.code}")
                    val body = resp.body ?: error("Empty response body")
                    val total = body.contentLength()
                    body.byteStream().use { input ->
                        FileOutputStream(dest).use { output ->
                            val buf = ByteArray(16 * 1024)
                            var downloaded = 0L
                            while (true) {
                                currentCoroutineContext().ensureActive()
                                val read = input.read(buf)
                                if (read < 0) break
                                output.write(buf, 0, read)
                                downloaded += read
                                if (total > 0L) {
                                    onProgress((downloaded.toFloat() / total.toFloat()).coerceIn(0f, 1f))
                                }
                            }
                        }
                    }
                }
                if (dest.length() > 128L) return
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                lastError = t
            }
        }
        throw lastError ?: IllegalStateException("所有下载地址均失败: $rawUrl")
    }

    private fun buildMirrorUrls(rawUrl: String): List<String> = when {
        rawUrl.startsWith("https://huggingface.co/") -> listOf(
            rawUrl.replaceFirst("https://huggingface.co/", "https://hf-mirror.com/"),
            rawUrl,
        )
        rawUrl.startsWith("https://github.com/") -> listOf(
            rawUrl,
            "https://ghfast.top/$rawUrl",
            "https://gh-proxy.com/$rawUrl",
        )
        else -> listOf(rawUrl)
    }

    fun openEngineIfReady(modelDir: File, threads: Int = MobeiTtsEngine.recommendedThreads()): MobeiTtsEngine? {
        if (!isModelReady(modelDir)) return null
        return MobeiTtsEngine.open(modelDir, threads)
    }
}
